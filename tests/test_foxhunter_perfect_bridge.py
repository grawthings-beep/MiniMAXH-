"""04A: exercise the AV bridge clocks, masks and motion selection without weights."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_bridge import (
    FoxHunterAVBridge, FoxHunterBridgeFinish, core_size, moving_start,
)


class PerfectBridgeContract(unittest.TestCase):
    def test_native_grid_and_comparison_durations(self):
        self.assertEqual(FoxHunterAVBridge.RETURN_TYPES, ("LATENT", "IMAGE", "AUDIO"))
        self.assertEqual(FoxHunterBridgeFinish.RETURN_TYPES, ("IMAGE", "AUDIO"))
        for n, count in ((141, 102), (158, 120), (192, 153), (243, 204),
                         (294, 255), (345, 306), (362, 324)):
            self.assertEqual(n - 78 + core_size(n), count)
        for n in (90, 120, 159, 379):
            with self.assertRaises(ValueError):
                core_size(n)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class PerfectBridgeTensors(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch

        class Joint:
            def __init__(self, tensors):
                self.tensors = tensors

        def empty(width, height, length):
            v = torch.zeros(1, 24, 2 + (length - 5) // 17 * 5, height // 16, width // 16)
            a = torch.zeros(1, 32, 2, round(length * 40 / 24))
            return {"samples": Joint([v, a])}, length

        def encode_audio(vae, track):
            wave = track["waveform"]
            self.assertEqual(wave.shape, (1, 2, 52000))
            return wave[..., ::800].unsqueeze(1).expand(1, 32, 2, 65), 65

        def encode_video(images):
            n, h, w, _ = images.shape
            self.assertEqual(n, 39)
            return images[0, 0, 0, 0].expand(1, 24, 12, h // 16, w // 16)

        self.vae = SimpleNamespace(encode=encode_video)
        api = SimpleNamespace(_empty_av_latent=empty, _encode_ref_audio=encode_audio)
        fake = patch.dict(sys.modules, {"comfy_extras.nodes_minimax_h3": api})
        fake.start()
        self.addCleanup(fake.stop)

    def track(self, frames):
        wave = self.t.linspace(-.7, .7, round(frames * 40 / 24) * 800)
        return {"waveform": self.t.stack((wave, -wave))[None], "sample_rate": 32000}

    def test_detect_motion_and_avoid_early_flash(self):
        movie = self.t.zeros(90, 32, 32, 3)
        movie[11] = 1  # transient, followed by more stills
        movie[25:65] = self.t.arange(40)[:, None, None, None] / 40
        movie[65:] = movie[64]
        self.assertEqual(moving_start(movie, 40), 25)
        with self.assertRaises(ValueError):
            moving_start(movie[:40], 40)

    def test_ends_hold_the_right_motion_and_sound_with_no_duplicate_frames(self):
        t = self.t
        anchor = t.arange(90, dtype=t.float32).view(-1, 1, 1, 1).expand(90, 32, 64, 3) / 90
        sound = self.track(90)
        for n in (141, 158, 192, 243, 294, 345, 362):
            with self.subTest(n=n):
                size = 40 if n in (158, 362) else 39
                latent, core, track = FoxHunterAVBridge().prepare(anchor, sound, self.vae, None, n)
                self.assertTrue(t.equal(core, anchor[8:8 + size]))
                v, a = latent["samples"].tensors
                vm, am = latent["noise_mask"].tensors
                self.assertTrue(t.all(v[:, :, :12] == core[-39, 0, 0, 0]))
                self.assertTrue(t.all(v[:, :, -12:] == core[0, 0, 0, 0]))
                self.assertTrue(t.equal(a[:, 0, :, :65], track["waveform"][..., -52000::800]))
                self.assertTrue(t.equal(a[:, 0, :, -65:], track["waveform"][..., :52000:800]))
                for mask, extent in ((vm.movedim(2, -1), 12), (am, 65)):
                    self.assertTrue(t.all(mask[..., :extent] == 0))
                    self.assertTrue(t.all(mask[..., -extent:] == 0))
                    self.assertTrue(t.all(mask[..., extent:-extent] == 1))

                bridge = t.arange(n, dtype=t.float32).view(-1, 1, 1, 1).expand(n, 32, 64, 3) / n
                decoded = self.track(n)
                original = track["waveform"].clone()
                output, audio = FoxHunterBridgeFinish().finish(bridge, decoded, core, track)
                self.assertTrue(t.equal(output[:size], core))
                self.assertTrue(t.equal(output[size:], bridge[39:-39]))
                self.assertTrue(t.equal(track["waveform"], original))
                wave = audio["waveform"]
                end = original.shape[-1]
                self.assertEqual(wave.shape, (1, 2, round(len(output) * 32000 / 24)))
                self.assertTrue(t.equal(wave[..., 160:end - 160], original[..., 160:-160]))
                self.assertTrue(t.equal(wave[..., end:], decoded["waveform"][..., 52000:52000 + wave.shape[-1] - end]))
                for k in (0, end):
                    self.assertLess(float((wave[..., k] - wave[..., k - 1]).abs().max()), .0001)

    def test_reject_wrong_audio_or_different_resolution(self):
        anchor = self.t.zeros(90, 32, 64, 3)
        with self.assertRaisesRegex(ValueError, "too short"):
            FoxHunterAVBridge().prepare(anchor, self.track(10), self.vae, None)
        with self.assertRaisesRegex(ValueError, "matching core"):
            FoxHunterBridgeFinish().finish(self.t.zeros(192, 64, 128, 3), self.track(192),
                                           anchor[:39], self.track(39))
