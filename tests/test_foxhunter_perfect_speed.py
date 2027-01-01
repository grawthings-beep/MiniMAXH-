"""CPU tests for the work saved by 04, and for the retained VAE context."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import perfect_finish as pf
from foxhunter_compat.perfect_speed import FoxHunterLoopPreset, FoxHunterLoopFinishPlan, window_plan


class SpeedPlan(unittest.TestCase):
    def test_work_bounds(self):
        for n in (102, 120, 153, 204, 255, 306, 324, 357):
            for compact in (False, True):
                chunks = window_plan(n, compact)
                self.assertEqual(sum(kept - 17 for _, _, kept in chunks), n)
                self.assertEqual(chunks[0][0], -51)
                for offset, length, kept in chunks:
                    self.assertEqual(offset % 17, 0)
                    self.assertEqual(length % 17, 5)
                    self.assertLessEqual(length, 124)
                    self.assertGreaterEqual(length - kept, 39)
                    self.assertGreaterEqual(kept, 34)
        self.assertEqual([n for _, n, _ in window_plan(204)], [107] * 4)
        self.assertEqual([n - 34 for _, n, _ in window_plan(204, True)], [90] * 3)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch required")
class SpeedExecution(unittest.TestCase):
    def test_new_plan_preserves_quality_windows_and_legacy_modes(self):
        import torch

        plan = FoxHunterLoopFinishPlan()
        self.assertEqual(len(plan.PRESETS), 5)
        for mode in plan.PRESETS:
            for sparse in (False, True):
                fast = mode in (plan.ACCELERATED, plan.HYBRID)
                sigmas, refine, compact, policy, optimized = plan.choose(mode, sparse, .2)
                old = FoxHunterLoopPreset().choose(plan.QUALITY if fast else mode, sparse, .2)
                self.assertTrue(torch.equal(sigmas, old[0]))
                self.assertEqual((refine, compact, policy.sparse), old[1:])
                self.assertEqual((policy.mode, policy.sigma, optimized), (mode, .2, fast))
                if fast:
                    self.assertEqual([n for _, n, _ in window_plan(204, compact)], [107] * 4)

    def test_modes(self):
        preset = FoxHunterLoopPreset()
        for name, steps, compact, sparse in [(preset.STANDARD, 2, True, True),
                                              (preset.FAST, 0, True, False),
                                              (preset.QUALITY, 4, False, False)]:
            sigmas, refine, small, enabled = preset.choose(name)
            self.assertEqual((len(sigmas)-1 if refine else 0, small, enabled), (steps, compact, sparse))
            self.assertFalse(preset.choose(name, sparse=False)[-1])
            self.assertEqual((sigmas[0].item(), sigmas[-1].item()), (.25, 0))
        with self.assertRaises(ValueError):
            preset.choose("invalid")

    def test_fast_skips_detail_but_retains_upscale_and_full_audio(self):
        import torch

        sigmas, refine, compact, _ = FoxHunterLoopPreset().choose(FoxHunterLoopPreset.FAST)
        rgb = torch.zeros(204, 16, 16, 3)
        sound = {"sample_rate": 32000, "waveform": torch.rand(1, 2, 272000)}
        high = torch.zeros(204, 32, 32, 3)
        with patch.object(pf, "_lbh_x2", return_value=high) as lbh:
            images, audio, fps, _, _ = pf.FoxHunterPerfectFinish().finish(
                rgb, sound, None, sigmas=sigmas, refine=refine, compact=compact)
            lbh.assert_called_once()
            self.assertEqual(len(lbh.call_args.args), 2)
            self.assertTrue(torch.equal(lbh.call_args.args[0], rgb))
            self.assertIsNone(lbh.call_args.args[1])
            self.assertEqual(lbh.call_args.kwargs, {"compact": True})
            self.assertIs(images, high)
            self.assertEqual(fps, 24)
            self.assertTrue(torch.equal(audio["waveform"], sound["waveform"]))

    def test_crop_only_vae_guards_and_align_audio_offsets(self):
        import torch

        # Represent each group of 17 frames by five rows with the same ID.
        # Add a marker to sampled rows, then check every delivered frame,
        # including the partial final hops of 5 and 13.5 seconds.
        for n in (102, 120, 153, 204, 255, 306, 324, 357):
            with self.subTest(frames=n):
                class Codec:
                    @staticmethod
                    def encode(x):
                        ids = x[::17, 0, 0, 0].mul(2 * n).round()
                        return ids.repeat_interleave(5)[:-3].reshape(1, 1, -1, 1, 1)

                    @staticmethod
                    def decode(z):
                        # Both original context blocks must reach the VAE;
                        # generate pixels only from the retained middle.
                        assert not (z[:, :, :5] < 0).any()
                        assert not (z[:, :, -5:] < 0).any()
                        marked = z[:, :, 5:-5]
                        assert (marked < 0).all()
                        origin = -marked[0, 0, 0, 0, 0] - 1 - 17
                        frames = (z.shape[2] - 2) // 5 * 17 + 5
                        values = (origin + torch.arange(frames)) % n
                        return (.5 + values / (n * 2)).view(-1, 1, 1, 1).expand(-1, 32, 32, 3)

                def detail(highs, windows):
                    for center, (start, length) in zip(highs, windows):
                        self.assertEqual(center.shape[2], (length - 5) // 17 * 5 + 2)
                        self.assertEqual(int(center[0, 0, 0, 0, 0]), start % n)
                        self.assertLessEqual(length, 90)
                    return [-x - 1 for x in highs]

                source = (torch.arange(n) / (2 * n)).view(-1, 1, 1, 1).expand(-1, 16, 16, 3)
                output = pf._upscale_loop(source, Codec(), lambda v, w, h: v, detail, compact=True)
                self.assertTrue(torch.allclose(output[:, ::2, ::2], .5 + source))
