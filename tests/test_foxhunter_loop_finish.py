"""FoxHunter 00 loop: synthetic endpoint and audio tests, no GPU or models."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.loop_finish import FoxHunterLoopFinish, cycle_frames


class LoopFinishTests(unittest.TestCase):
    def test_contract_and_disabled_passthrough(self):
        node = FoxHunterLoopFinish()
        ports = node.INPUT_TYPES()
        self.assertEqual(ports["optional"]["audio"], ("AUDIO",))
        for name in ("fps", "enabled"):
            self.assertTrue(ports["required"][name][1]["forceInput"])
        self.assertFalse(ports["required"]["enabled"][1]["default"])
        self.assertEqual(node.RETURN_TYPES, ("IMAGE", "AUDIO"))
        images, audio = object(), object()
        out, sound = node.finish(images, audio, 0, False)
        self.assertIs(out, images)
        self.assertIs(sound, audio)

    def test_preview_only_placeholder_and_silent_clip(self):
        finish = FoxHunterLoopFinish().finish
        placeholder = [0, 0]
        out, sound = finish(placeholder, fps=24, enabled=True)
        self.assertIs(out, placeholder)
        self.assertIsNone(sound)
        self.assertEqual(finish([0, 1, 2, 3, 0], None, 24, True), ([0, 1, 2, 3], None))

    def test_rife_repeats_final_image_until_end_of_its_frame_period(self):
        for n in range(124, 363, 17):
            for fps in (24, 30, 48, 59.94, 60):
                with self.subTest(n=n, fps=fps):
                    length = int(n / 24 * fps)
                    count = cycle_frames(length, fps)
                    self.assertLess((count - 1) / fps, (n - 1) / 24)
                    self.assertGreaterEqual(count / fps, (n - 1) / 24)
        self.assertEqual(cycle_frames(247, 48), 246)

    def test_invalid_clock(self):
        for count, fps in ((1, 24), (124, 0), (124, -1), (124, float("nan"))):
            with self.assertRaises(ValueError):
                cycle_frames(count, fps)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class LoopAudioTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        self.finish = FoxHunterLoopFinish().finish

    def test_generated_audio_and_rife_preserve_sync_and_inputs(self):
        t = self.t
        # H3: 124/24 seconds, rounded to the 40 Hz audio latent clock.
        rate = 32000
        samples = t.full((1, 2, 207 * 800), .125)
        samples[:, 1] = -.25
        samples[..., -3200:] *= 2
        samples[..., 87000] = .875
        original = samples.clone()
        audio = {"sample_rate": rate, "waveform": samples, "tag": "untouched"}
        for fps, frames, expected in ((24, 124, 123), (48, 248, 246), (60, 310, 308)):
            with self.subTest(fps=fps):
                images = t.arange(frames).reshape(-1, 1, 1, 1)
                out, sound = self.finish(images, audio, fps, True)
                self.assertEqual(out.data_ptr(), images.data_ptr())
                self.assertEqual(len(out), expected)
                period = round(rate * expected / fps)
                result = sound["waveform"]
                self.assertEqual(result.shape, (1, 2, period))
                self.assertEqual(result.device.type, "cpu")
                self.assertEqual(sound["tag"], "untouched")
                self.assertTrue(t.equal(result[..., 0], samples[..., period]))
                self.assertTrue(t.equal(result[..., -1], result[..., 0]))
                self.assertTrue(t.equal(result[..., 960:], samples[..., 960:period]))
                self.assertTrue((result.abs() >= .125).all())
        self.assertTrue(t.equal(samples, original))

    def test_splice_avoids_click_on_a_nonperiodic_tone(self):
        t = self.t
        tone = t.sin(t.arange(165600, dtype=t.float64) * (2 * t.pi * 223 / 32000))
        audio = {"sample_rate": 32000, "waveform": tone.reshape(1, 1, -1)}
        _, sound = self.finish(range(124), audio, 24, True)
        result = sound["waveform"].flatten()
        self.assertGreater(abs(tone[0] - tone[len(result) - 1]).item(), .7)
        # A cyclic read must not create jumps louder than an ordinary sample step.
        self.assertLess((result.roll(1) - result).abs().max().item(), .045)

    def test_no_usable_overlap_or_small_decoder_shortfall(self):
        t = self.t
        for length in (3960, 4000, 4001):
            with self.subTest(length=length):
                samples = t.linspace(.1, .6, length).reshape(1, 1, -1)
                audio = {"sample_rate": 8000, "waveform": samples}
                _, sound = self.finish(range(13), audio, 24, True)
                result = sound["waveform"]
                self.assertEqual(result.shape, (1, 1, 4000))
                self.assertTrue(t.equal(result[..., 32:3960], samples[..., 32:3960]))
                self.assertEqual(result[..., -1].item(), result[..., 0].item())
                self.assertTrue((result >= .1).all())

    def test_missing_or_bad_generated_samples_rejected(self):
        for waveform in (self.t.zeros(1, 2, 0), self.t.zeros(1, 2, 5), self.t.zeros(2, 4000)):
            with self.assertRaises(ValueError):
                self.finish(range(13), {"sample_rate": 8000, "waveform": waveform}, 24, True)
