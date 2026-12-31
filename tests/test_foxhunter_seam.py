"""Synthetic motion only. No GPU, network or user video needed."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.extend import FoxHunterAppendVideo
from foxhunter_compat.seam import analyze, distance, midpoint, move


class Seam(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(45)
        self.a = cv2.resize(rng.integers(30, 215, (24, 36, 3), dtype=np.uint8), (216, 144))
        self.old = np.stack([self.a]*22)

    def plan(self, tail, strong=False):
        return analyze(self.old, np.concatenate([self.old, tail]).astype(np.float32)/255, strong)

    def test_api_and_noop(self):
        choices, config = FoxHunterAppendVideo.INPUT_TYPES()["optional"]["seam_mode"]
        self.assertEqual(choices, ["OFF", "AUTO", "STRONG"])
        self.assertEqual(config["default"], "OFF")
        for b in [self.a, 255-self.a, np.zeros_like(self.a)]:
            plan = self.plan([b]*4, True)
            self.assertEqual(plan.cut, 22)
            self.assertFalse(plan.bridge)
            np.testing.assert_array_equal(plan.correct(b, 0), b)

    def test_shift_and_tint(self):
        b = move(self.a, [3, -4]) + np.uint8([8, 5, 3])
        plan = self.plan([b]*16)
        self.assertLess(distance(plan.correct(b, 0), self.a), distance(b, self.a)*0.15)
        np.testing.assert_array_equal(plan.correct(b, 8), b)
        self.assertFalse(plan.bridge)

    def test_existing_pan_is_not_a_jump(self):
        clip = np.stack([move(self.a, [i, 0]) for i in range(30)])
        plan = analyze(clip[:22], clip.astype(np.float32)/255, True)
        self.assertFalse(plan.bridge)
        self.assertEqual(plan.cut, 22)
        np.testing.assert_array_equal(plan.correct(clip[22], 0), clip[22])

    def test_motion_and_exposure_pulse(self):
        # The first few frames can flicker on top of a sustained cast.
        # Track the scene motion rather than flattening it with a crossfade.
        shifts = [[2, 2, -7], [4, 5, -3], [-2, -1, -9]] + [[0, 1, -5]] * 9
        original = [move(self.a, [i + 1, 0]) for i in range(len(shifts))]
        tail = [(im + np.array(s)).astype(np.uint8) for im, s in zip(original, shifts)]
        old = np.stack([move(self.a, [i-21, 0]) for i in range(22)])
        clip = np.concatenate([old, tail]).astype(np.float32)/255
        plan = analyze(old, clip)
        legacy = analyze(old, clip, color_match=False)
        corrected = [plan.correct(f, i) for i, f in enumerate(tail)]
        for i in range(4):
            self.assertLess(distance(corrected[i], original[i]), 1)
        self.assertLess(distance(corrected[2], original[2]),
                        distance(legacy.correct(tail[2], 2), original[2]))
        self.assertTrue(0 < distance(corrected[5], tail[5]) < distance(corrected[3], tail[3]))
        np.testing.assert_array_equal(corrected[8:], tail[8:])

    def test_pulse_matcher_rejects_flash_local_edit_cut_and_fast_pan(self):
        bright = self.a + 10
        patch = self.a.copy()
        patch[:, :80] += 12
        cut = np.flip(self.a, axis=0) + 6
        fast = move(self.a, [25, 0]) + 6
        ramp = [self.a + i*2 for i in range(1, 5)]
        for tail in ([bright, self.a, self.a, self.a], [patch]*4, [cut]*4, [fast]*4, ramp):
            plan = self.plan(tail)
            np.testing.assert_array_equal(plan.color, 0)
            if plan.color_curve is not None:
                np.testing.assert_array_equal(plan.color_curve, 0)
            np.testing.assert_array_equal(plan.correct(tail[0], 0), tail[0])

    def test_early_splice_and_generated_entry_are_checked_separately(self):
        # The overlapping guide matches until just before it ends. AUTO
        # cuts early; the new content then introduces a different bias.
        clip = np.stack([self.a]*34)
        for i in range(18, 22):
            clip[i] += (i-17)*4
        clip[22:] += 9
        plan = analyze(self.old, clip.astype(np.float32)/255)
        self.assertLess(plan.cut, 22)
        entry = 22 - plan.cut
        before = plan.correct(clip[21], entry - 1)
        after = plan.correct(clip[22], entry)
        self.assertLess(distance(before, after), distance(clip[21], clip[22]))
        np.testing.assert_array_equal(plan.correct(clip[30], entry+8), clip[30])

    def test_earlier_cut_only_when_guide_is_usable(self):
        clip = np.stack([self.a]*30)
        for i in range(18, 30):
            clip[i] += min(i-17, 5)*4
        clip = clip.astype(np.float32)/255
        self.assertIn(analyze(self.old, clip).cut, range(16, 20))
        self.assertEqual(analyze(self.old, clip, allow_earlier=False).cut, 22)
        self.assertEqual(analyze(self.old[:1], clip).cut, 1)

    def test_strong_interpolation_and_rejection(self):
        b = move(self.a, [4, 0])
        mid = midpoint(self.a, b, b)
        self.assertLess(distance(mid, move(self.a, [2, 0])), distance(self.a, b)*0.2)
        self.assertIs(midpoint(self.a, b, 255-self.a), b)
        local = self.a.copy()
        local[:, :80] = b[:, :80]
        self.assertFalse(self.plan([local]*8).bridge)
        self.assertTrue(self.plan([local]*8, True).bridge)
        self.assertLess(distance(midpoint(self.a, local, local), self.a), distance(local, self.a))
