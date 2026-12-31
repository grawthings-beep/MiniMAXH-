"""Shot-specific 01 grades. No source footage, model or GPU needed."""
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import extend
from foxhunter_compat.seam import analyze, distance
from foxhunter_compat.tone_curve import Y, apply_tone, fit_tones


class ToneCurve(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(450)
        texture = cv2.resize(rng.integers(-30, 31, (27, 35), dtype=np.int16), (224, 148))
        levels = np.linspace(36, 216, 224)[None, :] + texture
        self.frame = np.clip(levels[..., None] + [8, -4, 2], 10, 245).astype(np.uint8)
        self.head = [self.frame] * 22

    def shifted(self, i, sign=1):
        # Shadows and highlights move apart over the first few frames.
        y = self.frame @ Y
        amount = min(i/3, 1.)
        dy = np.interp(y, [0, 50, 105, 155, 208, 255],
                       [0, -5-4*amount, -2, -1+3*amount, 5*amount, 0])
        return np.clip(np.rint(self.frame + sign * dy[..., None]), 0, 255).astype(np.uint8)

    def plan(self, tail, **opts):
        return analyze(np.stack(self.head), np.stack(self.head + tail).astype(np.float32)/255, **opts)

    def test_per_clip_grade_settles_then_holds_in_both_directions(self):
        for sign in (1, -1):
            frames = [self.shifted(i, sign) for i in range(30)]
            plan = self.plan(frames)
            self.assertIn("階調補正", plan.color_status)
            for i in (0, 2, 5, 8, 24, 29):
                fixed = plan.correct(frames[i], i)
                self.assertLess(distance(fixed, self.frame), distance(frames[i], self.frame)*.40)
                self.assertEqual(fixed.dtype, np.uint8)
            np.testing.assert_array_equal(plan.correct(frames[5], 5), plan.correct(frames[5], 29))
            # Old and very short modes never invoke the new sustained correction.
            for opts in (dict(color_reference="PULSE"), dict(color_match=False)):
                old = self.plan(frames, **opts)
                np.testing.assert_array_equal(old.correct(frames[24], 24), frames[24])
            self.assertIsNone(self.plan(frames[:16]).tones)

    def test_early_cut_does_not_grade_guide_and_cut_releases_grade(self):
        frames = [self.shifted(i) for i in range(34)]
        frames[14] = cv2.add(self.frame, (50, 50, 50, 0))
        frames[22:] = [255 - self.frame]*12
        with patch("foxhunter_compat.seam.choose_cut", return_value=18):
            plan = self.plan(frames, color_reference="LOCAL", strong=True)
        self.assertEqual(plan.cut, 18)
        self.assertIsNotNone(plan.tones)
        self.assertTrue(plan.reset_anchor)
        for i in range(4):
            np.testing.assert_array_equal(plan.correct(self.frame, i), self.frame)
        for i in (0, 8, 16):
            self.assertLess(distance(plan.correct(frames[i], i+4), self.frame), 1.5)
        for i in (14, 22, 33):
            np.testing.assert_array_equal(plan.correct(frames[i], i+4), frames[i])

    def test_no_carry_for_flash_local_change_ramp_or_missing_evidence(self):
        src = self.frame[::4, ::4].reshape(-1, 3).astype(np.float32)
        def pair(frame):
            val = frame[::4, ::4].reshape(-1, 3).astype(np.float32)
            return val, src-val
        bias = pair(self.shifted(4))
        same = pair(self.frame)
        local = self.frame.copy()
        local[:, :70] = self.shifted(4)[:, :70]
        ramp = [pair(cv2.convertScaleAbs(self.frame, alpha=1+.012*i, beta=-1.4*i))
                for i in range(2, 14)]
        for probes in ([bias] + [same]*11, [bias]*6 + [same]*6, [bias]*8 + [None]*4,
                       [pair(local)]*12, [same]*12, ramp, [pair(self.frame + 5)]*12):
            self.assertIsNone(fit_tones(probes, None))

    def test_single_luma_index_and_saturation_no_wrap(self):
        image = np.array([[[254, 114, 0], [28, 22, 24]]], np.uint8)
        lut = np.zeros((256, 3), np.float32)
        lut[130:160] = [4., 2., -5.]
        np.testing.assert_array_equal(apply_tone(image, lut), [[[255, 116, 0], [28, 22, 24]]])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_encoded_bt709_source_and_delivery(self):
        tags = dict(color_space="bt709", color_range="tv", color_primaries="bt709", color_transfer="bt709")
        config = SimpleNamespace(width=224, height=148, stream=tags)
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td)/"head.mp4", Path(td)/"result.mp4"
            def batch(frames):
                return np.stack(frames).astype(np.float32)/255
            extend.encode_new(src, batch(self.head), config)
            original = extend.inspect_source(src, 22)
            frames = batch(self.head + [self.shifted(i) for i in range(26)])
            info = {}
            extend.join(original, frames, np.zeros((len(frames)*extend.SPF, 2), np.float32),
                        extend.RATE, out, "AUTO", audit=info)
            self.assertIn("階調補正", info["color_status"])
            result = extend.inspect_source(out, 22)
            self.assertEqual(result.frames, 48)
            images = extend.read_video(result, 224, 148, count=27, end=48)
            for i in (1, 9, 25):
                diff = images[i].astype(float) - images[0]
                self.assertLess(abs(diff.mean((0, 1))).max(), 1.35)
                for band in (diff[:, :44], diff[:, -44:]):
                    self.assertLess(abs(band.mean()), 2.)
