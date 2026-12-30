"""04's AV clock, circular SR windows, interpolation and preview (CPU)."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import perfect_finish as pf
from foxhunter_compat import perfect_detail as pd


class PerfectFinishContract(unittest.TestCase):
    def test_graph_interface(self):
        node = pf.FoxHunterPerfectFinish()
        self.assertEqual(node.RETURN_TYPES, ("IMAGE", "AUDIO", "FLOAT", "IMAGE", "AUDIO"))
        self.assertEqual(node.RETURN_NAMES, ("images", "audio", "fps", "check_images", "check_audio"))
        ports = node.INPUT_TYPES()["required"]
        self.assertEqual(list(ports), ["images", "audio", "vae", "upscale", "rife"])
        self.assertTrue(ports["upscale"][1]["default"])
        self.assertFalse(ports["rife"][1]["default"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class PerfectFinishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.t = torch
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def cycle(self, n):
        return (self.t.arange(n) / n).reshape(n, 1, 1, 1).expand(-1, 16, 16, 3)

    def audio(self, n):
        return {"sample_rate": 32000,
                "waveform": self.t.linspace(-0.5, 0.5, round(n * 32000 / 24)).view(1, 1, -1)}

    def test_h3_windows_wrap_crop_overlap_and_preserve_phase(self):
        t = self.t
        for n in (102, 120, 153, 154, 204):
            with self.subTest(n=n):
                windows = []

                def encode(batch):
                    self.assertEqual(len(batch) % 17, 5)
                    self.assertLessEqual(len(batch), 124)
                    ids = (batch[:, 0, 0, 0] * n).round().long()
                    self.assertTrue(t.all(ids.diff() % n == 1))
                    windows.append(ids)
                    return batch

                def upscale(encoded, w, h):
                    self.assertEqual((w, h), (32, 32))
                    return encoded.repeat_interleave(2, 1).repeat_interleave(2, 2)

                def decode(video):
                    # Decoder context is unreliable near both ends.
                    video[:17] = 0
                    video[-17:] = 0
                    return video.unsqueeze(0)

                vae = type("MockVAE", (), {"encode": staticmethod(encode), "decode": staticmethod(decode)})
                source = self.cycle(n)
                output = pf._upscale_loop(source, vae, upscale)
                self.assertEqual(output.shape, (n, 32, 32, 3))
                self.assertTrue(t.allclose(output[:, ::2, ::2], source))
                self.assertTrue(t.any(windows[0][17:-17].diff() == 1 - n))

    def test_refine_preserves_cycle_and_audio_phase_at_all_supported_lengths(self):
        from types import SimpleNamespace
        t = self.t
        vae = SimpleNamespace(encode=lambda x: x, decode=lambda x: x)

        def lbh(images, vae, detail, compact=False):
            self.assertFalse(compact)
            return pf._upscale_loop(images, vae, lambda x, w, h: x.repeat_interleave(
                2, 1).repeat_interleave(2, 2), detail)

        def sample(highs, windows, wave, **options):
            self.assertEqual(len(highs), len(windows))
            self.assertEqual(windows[0][0], -51)
            for high, (offset, length) in zip(highs, windows):
                self.assertEqual(len(high), length)
                self.assertEqual(length % 17, 5)
                self.assertLessEqual(length, 124)
                pcm, count = pd._audio_window(wave, offset, length)
                self.assertEqual(count, round(length * 40 / 24))
                self.assertEqual(pcm.shape, (1, count * 800, 2))
                idx = round(offset * 32000 / 24) % wave.shape[-1]
                self.assertTrue(t.equal(pcm[:, 0], wave[..., idx]))
                self.assertAlmostEqual(high[0, 0, 0, 0].item(), idx / wave.shape[-1], places=5)
            return [x * .8 for x in highs]

        for n in (102, 120, 153, 204):
            with self.subTest(n=n), patch.object(pf, "_lbh_x2", lbh), patch.object(pd, "refine_windows", sample):
                image = self.cycle(n)
                audio = self.audio(n)
                audio["waveform"] = audio["waveform"].repeat(1, 2, 1)
                before = audio["waveform"].clone()
                opts = dict.fromkeys(("noise", "guider", "sampler", "sigmas", "audio_vae"), object())
                out, sound, fps, check, _ = pf.FoxHunterPerfectFinish().finish(
                    image, audio, vae, True, False, refine=True, **opts)
                self.assertEqual(out.shape, (n, 32, 32, 3))
                self.assertTrue(t.allclose(out[:, ::2, ::2], image * .8))
                self.assertEqual((fps, len(check)), (24, n * 2))
                self.assertTrue(t.equal(sound["waveform"], before))

    def test_refine_does_not_run_without_upscale_or_in_legacy_graphs(self):
        image, audio = self.cycle(120), self.audio(120)
        finish = pf.FoxHunterPerfectFinish().finish
        with patch.object(pf, "_lbh_x2", return_value=image) as lbh:
            finish(image, audio, None, upscale=False, refine=True)
            lbh.assert_not_called()
            finish(image, audio, None)
            self.assertEqual(len(lbh.call_args.args), 2)
            with self.assertRaisesRegex(ValueError, "refine requires"):
                finish(image, audio, None, refine=True)

    def test_rife_interpolates_across_end_once_no_endpoint_hold(self):
        t = self.t

        def interpolate(part, **kwargs):
            self.assertLessEqual(len(part), 9)
            self.assertEqual(kwargs["source_fps"], 24)
            self.assertEqual(kwargs["target_fps"], 48)
            doubled = part.repeat_interleave(2, dim=0)
            doubled[1:-1:2] = (part[:-1] + part[1:]) / 2
            return doubled

        for n in (102, 120, 153, 154, 204):
            images = self.cycle(n)
            result = pf._double_fps(images, interpolate)
            self.assertEqual(len(result), n * 2)
            self.assertTrue(t.equal(result[::2], images))
            self.assertTrue(t.equal(result[1::2], (images + images.roll(-1, 0)) / 2))

    def test_check_video_and_audio_are_two_cycles_with_identical_timing(self):
        finish = pf.FoxHunterPerfectFinish().finish
        n = 120
        images = self.cycle(n)
        audio = self.audio(n)
        with patch.object(pf, "_lbh_x2") as upscale:
            out, sound, fps, check, repeated = finish(images, audio, None, False, False)
            upscale.assert_not_called()
        self.assertEqual(fps, 24.0)
        self.assertTrue(self.t.equal(images, out))
        self.assertTrue(self.t.equal(audio["waveform"], sound["waveform"]))
        self.assertTrue(self.t.equal(check, images.repeat(2, 1, 1, 1)))
        self.assertTrue(self.t.equal(repeated["waveform"], audio["waveform"].repeat(1, 1, 2)))
        self.assertEqual(len(check) / fps, repeated["waveform"].shape[-1] / repeated["sample_rate"])
        small = pf._preview(self.t.rand(17, 800, 64, 3))
        self.assertEqual(small.shape, (34, 512, 40, 3))
        self.assertTrue(self.t.equal(small[:17], small[17:]))

    def test_bad_audio_rejected_before_loading_weights(self):
        with self.assertRaisesRegex(ValueError, "audio"):
            pf.FoxHunterPerfectFinish().finish(self.cycle(120), self.audio(121), None)
