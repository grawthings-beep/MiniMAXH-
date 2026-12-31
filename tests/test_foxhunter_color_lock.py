"""Regression tests for 01 colour carry; no user media or GPU required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.seam import analyze, distance


class ColorLock(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(72)
        self.ref = cv2.resize(rng.integers(30, 220, (18, 23, 3), np.uint8), (128, 96))
        self.cast = cv2.transform(self.ref, np.float32([
            [1.09, -.02, 0, -6], [.02, 1.04, 0, -5], [0, -.03, 1.08, -10]]))
        self.old = np.stack([self.ref] * 39)

    def plan(self, prefix, tail, **options):
        full = np.stack([prefix] * 39 + tail).astype(np.float32) / 255
        return analyze(self.old, full, allow_earlier=False, **options)

    def test_persistent_and_unmasked_entry_only(self):
        for prefix in (self.cast, self.ref):
            plan = self.plan(prefix, [self.cast] * 32)
            for i in (0, 8, 24, 31):
                self.assertLess(distance(plan.correct(self.cast, i), self.ref),
                                distance(self.cast, self.ref)*.32)
        for options in ({"color_reference": "PULSE"}, {"color_match": False}):
            plan = self.plan(self.cast, [self.cast] * 32, **options)
            np.testing.assert_array_equal(plan.correct(self.cast, 24), self.cast)

    def test_only_guide_is_biased(self):
        plan = self.plan(self.cast, [self.ref] * 32)
        for i in (0, 8, 24):
            np.testing.assert_array_equal(plan.correct(self.ref, i), self.ref)

    def test_early_handoff_cannot_hide_a_cut_at_entry(self):
        other = 255 - self.ref
        clip = np.stack([self.cast]*39 + [other]*30).astype(np.float32) / 255
        with patch("foxhunter_compat.seam.choose_cut", return_value=34):
            plan = analyze(self.old, clip)
        self.assertTrue(plan.reset_anchor)
        self.assertEqual(plan.cut, 39)
        np.testing.assert_array_equal(plan.correct(other, 0), other)

    def test_flash_scene_cut_and_ramp(self):
        other = 255 - self.ref
        clip = [self.cast]*14 + [self.ref+34] + [self.cast]*8 + [other]*8
        plan = self.plan(self.cast, clip)
        self.assertTrue(plan.reset_anchor)
        for i in (14, 23, 26):
            np.testing.assert_array_equal(plan.correct(clip[i], i), clip[i])
        self.assertLess(distance(plan.correct(self.cast, 17), self.ref), 2)
        ramp = [self.ref + i for i in range(1, 29)]
        plan = self.plan(self.ref, ramp)
        for i in (0, 4, 19):
            np.testing.assert_array_equal(plan.correct(ramp[i], i), ramp[i])

    def test_first_reference_is_weak_and_deferred(self):
        anchor = self.old[-5:] + 10
        first = self.plan(self.ref, [self.ref]*30, anchor=anchor)
        local = self.plan(self.ref, [self.ref]*30, anchor=anchor, color_reference="LOCAL")
        np.testing.assert_array_equal(first.correct(self.ref, 0), self.ref)
        np.testing.assert_array_equal(local.correct(self.ref, 24), self.ref)
        delta = distance(first.correct(self.ref, 24), self.ref)
        self.assertTrue(1 < delta <= 4, delta)
        unrelated = self.plan(self.ref, [self.ref]*30, anchor=255-anchor)
        np.testing.assert_array_equal(unrelated.correct(self.ref, 24), self.ref)
