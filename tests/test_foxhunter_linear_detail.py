"""Bounded, time-aligned 00/01 detail with a fake CPU LBH and joint sampler."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import linear_detail as ld


class LinearGrid(unittest.TestCase):
    def test_windows_cover_once_plus_exact_overlap(self):
        for blocks in range(30):
            n = blocks * 5 + 2
            windows = list(ld._windows(n))
            self.assertEqual(windows[0][0], 0)
            self.assertEqual(windows[-1][1], n)
            for j, (start, stop) in enumerate(windows):
                self.assertEqual(start, 15 * j)
                self.assertLessEqual(ld._frames(stop - start), 73)
                if j:
                    self.assertEqual(ld._frames(windows[j-1][1] - start), 22)
            self.assertEqual(ld._frames(n), blocks * 17 + 5)
        with self.assertRaises(ValueError):
            list(ld._windows(45))  # circular input, not native H3


class AV:
    def __init__(self, tensors):
        self.tensors = tensors


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class LinearDetail(unittest.TestCase):
    def setUp(self):
        import torch as t
        self.t = t
        self.addCleanup(t.set_num_threads, t.get_num_threads())
        t.set_num_threads(1)
        self.seen = []
        self.fields = []
        self.sigma = t.tensor([.25, .125, 0.])
        self.noise = SimpleNamespace(seed=42, generate_noise=self.field)
        mm = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        load = SimpleNamespace(execute=lambda name: (name,))
        patched = patch.dict(sys.modules, {
            "comfy": SimpleNamespace(model_management=mm),
            "comfy.model_management": mm,
            "comfy_extras.nodes_hunyuan": SimpleNamespace(LatentUpscaleModelLoader=load),
            "comfy_extras.nodes_minimax_h3": SimpleNamespace(
                _encode_ref_audio=None,
                MiniMaxH3LatentUpscaleWithModel=SimpleNamespace(execute=self.lbh)),
            "comfy_extras.nodes_custom_sampler": SimpleNamespace(
                SamplerCustomAdvanced=SimpleNamespace(execute=self.sample)),
        })
        patched.start()
        self.addCleanup(patched.stop)

    def clip(self, n):
        t = self.t
        video = t.arange(n).float().view(1, 1, -1, 1, 1).expand(1, 24, n, 2, 2)
        track = t.arange(round(ld._frames(n) / 24 * 40)).float()
        return {"samples": AV([video, track.view(1, 1, 1, -1).expand(1, 32, 2, -1)])}

    def field(self, latent):
        video = latent["samples"]
        self.fields.append(video.shape[2])
        return self.t.arange(video.shape[2]).float().view(1, 1, -1, 1, 1).expand_as(video)

    def lbh(self, name, latent, width, height):
        self.assertIn("3d_conv", name)
        self.assertEqual((width, height), (96, 64))
        video = latent["samples"]
        self.assertLessEqual(video.shape[2], 32)
        self.assertTrue((video[0, 0, :, 0, 0].diff() == 1).all())
        return (dict(samples=video[:, :, :, :1, :1].expand(-1, -1, -1, 4, 6)),)

    def sample(self, noise, guider, sampler, sigmas, latent):
        video, audio = latent["samples"].tensors
        vm, am = latent["noise_mask"].tensors
        field, silent = noise.generate_noise(latent).tensors
        self.assertEqual(noise.seed, 42)
        self.assertIs(sigmas, self.sigma)
        self.assertEqual(vm.shape, video[:, :1].shape)
        self.assertFalse(am.any() or silent.any())
        start = len(self.seen) * 15
        n = video.shape[2]
        self.assertTrue(self.t.equal(field[0, 0, :, 0, 0], self.t.arange(start, start + n)))
        offset = len(self.seen) * 85
        tokens = round(ld._frames(n) / 24 * 40)
        expected = self.t.arange(offset, offset + tokens)
        expected[expected >= getattr(self, "track_length", offset + tokens)] = 0
        self.assertTrue(self.t.equal(audio[0, 0, 0], expected))
        self.seen.append(vm.clone())
        # Deliberately disregard masks: the wrapper must keep the original
        # pinned rows and audio even when the sampler changes those outputs.
        return (dict(samples=AV([video + field + 1., -audio])),)

    def finish(self, clip, source=None):
        return ld.finish_linear(clip, 96, 64, None, self.noise, None, None, self.sigma, source=source)

    def test_exact_linear_temporal_and_audio_positions(self):
        for n in (2, 7, 22, 27, 37, 47, 72, 107, 142):
            with self.subTest(rows=n):
                self.seen.clear()
                self.fields.clear()
                clip = self.clip(n)
                out = self.finish(clip)
                video, sound = out["samples"].tensors
                self.assertEqual(video.shape, (1, 24, n, 4, 6))
                self.assertEqual(self.fields, [n])
                self.assertIs(sound, clip["samples"].tensors[1])
                self.assertTrue(self.t.equal(video[0, 0, :, 0, 0], 2 * self.t.arange(n) + 1))

    def test_mask39_uses_target_resolution_handoff(self):
        t = self.t
        src = SimpleNamespace(method="MASK_39", handoff="demo.safetensors")
        tail = (t.full((1, 24, 12, 4, 6), -1.), t.full((1, 32, 2, 65), -1.))
        clip = self.clip(47)
        with patch("foxhunter_compat.handoff.read_tail", return_value=tail) as load:
            out = self.finish(clip, src)
            load.assert_called_once_with(src.handoff)
        result, audio = out["samples"].tensors
        self.assertTrue(t.equal(result[:, :, :12], tail[0]))
        self.assertTrue((result[:, :, 12:] > 0).all())
        self.assertFalse(self.seen[0][:, :, :12].any())
        self.assertTrue(all(mask.all() for mask in self.seen[1:]))
        self.assertIs(audio, clip["samples"].tensors[1])
        self.assertTrue((clip["samples"].tensors[0] >= 0).all())

    def test_mp4_prefix_uses_only_the_real_39_frames_at_finish_size(self):
        import numpy as np

        src = SimpleNamespace(method="MASK_39", handoff="MP4", overlap=39, frames=12000)
        clip = self.clip(47)
        tail = self.t.rand(1, 24, 12, 4, 6)

        def encode(frames):
            self.assertEqual(frames.shape, (39, 64, 96, 3))
            return tail

        pixels = np.zeros((39, 64, 96, 3), dtype="uint8")
        with patch("foxhunter_compat.extend.read_video", return_value=pixels) as read:
            out = ld.finish_linear(clip, 96, 64, SimpleNamespace(encode=encode),
                                   self.noise, None, None, self.sigma, source=src)
        read.assert_called_once_with(src, 96, 64, count=39, end=12000)
        self.assertTrue(self.t.equal(out["samples"].tensors[0][:, :, :12], tail))

    def test_spatial_mask_resized_and_invalid_audio_rejected(self):
        t = self.t
        clip = self.clip(37)
        mask = t.ones_like(clip["samples"].tensors[0][:, :1])
        mask[:, :, :1] = 0
        clip["noise_mask"] = AV([mask, None])
        out = self.finish(clip)
        self.assertNotIn("noise_mask", out)
        self.assertFalse(out["samples"].tensors[0][:, :, :1].any())
        clip["samples"].tensors[1] = t.zeros(1, 32, 1, 30)
        with self.assertRaisesRegex(ValueError, "24 fps"):
            self.finish(clip)

    def test_user_audio_can_be_shorter_or_longer_without_changing_output(self):
        for length in (60, 206, 207, 208, 800):
            self.seen.clear()
            self.track_length = length
            clip = self.clip(37)
            track = self.t.arange(length).float().view(1, 1, 1, -1).expand(1, 32, 2, -1)
            clip["samples"].tensors[1] = track
            self.assertIs(self.finish(clip)["samples"].tensors[1], track)

    def test_decode_drops_only_internal_vae_guards(self):
        t = self.t
        for n in (7, 22, 27, 37, 47, 107):
            def decode(video):
                start = int(video[0, 0, 0, 0, 0])
                count = ld._frames(video.shape[2])
                self.assertLessEqual(count, 73)
                ids = start // 5 * 17 + t.arange(count).float()
                if start:
                    ids[:5] = -1
                if start + video.shape[2] < n:
                    ids[-5:] = -1
                return ids.reshape(1, -1, 1, 1, 1).expand(1, -1, 32, 32, 3)

            out = ld.decode_linear(self.clip(n), SimpleNamespace(decode=decode))
            self.assertTrue(t.equal(out[:, 0, 0, 0], t.arange(ld._frames(n))))
