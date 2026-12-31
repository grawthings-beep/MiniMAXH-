"""Synthetic 01 RGB probes, without model weights, source video or a GPU."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.color_fit import fit_color


def pan(image, pixels):
    return cv2.warpAffine(image, np.float32([[1, 0, pixels], [0, 1, 0]]),
                          image.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)


class ColorFit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(45)
        self.a = self.scene()

    def scene(self):
        return cv2.resize(self.rng.integers(30, 215, (16, 24, 3), dtype=np.uint8), (144, 96))

    def test_39_same_time_pairs_matrix_with_motion_noise_occlusions_and_flashes(self):
        mix = np.float32([[1.09, -.11, .02, -3], [-.02, 1.08, -.06, 3], [-.04, -.04, 1.08, 1]])
        old = [pan(self.a, i % 10 - 4) for i in range(39)]
        new = []
        for i, frame in enumerate(old):
            noise = self.rng.normal(0, 1.5, frame.shape)
            b = cv2.add(pan(cv2.transform(frame, mix), 2), noise, dtype=cv2.CV_8U)
            b[:, :12] = 255
            b[30:52, 20:65] = 123
            if i in (1, 9, 13, 38):
                b[:] = 255
            new.append(b)
        result = fit_color(old, new)
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (3, 4))
        self.assertEqual(result.dtype, np.float32)
        # Measure on *another* scene. The moving patch and clipped border
        # should not teach a map that only works in the training frames.
        unseen = self.scene()
        tinted = cv2.transform(unseen, mix)
        self.assertLess(cv2.absdiff(cv2.transform(tinted, result), unseen).mean(), .5)

    def test_temporal_offset_with_motion(self):
        following = [pan(self.a, i) + np.uint8([6, 3, 8]) for i in range(1, 6)]
        result = fit_color([self.a] * 5, following, temporal=True)
        np.testing.assert_allclose(result[:, :3], np.eye(3), atol=1e-6)
        np.testing.assert_allclose(result[:, 3], [-6, -3, -8], atol=.25)

    def test_opposite_shadow_and_highlight_shifts_at_same_mean(self):
        new = cv2.convertScaleAbs(self.a, alpha=1.09, beta=-11)
        self.assertLess(abs(new.mean() - self.a.mean()), .5)
        result = fit_color([self.a] * 5, [new] * 5)
        np.testing.assert_array_equal(result[:, :3], np.diag(np.diag(result)))
        fixed = cv2.transform(new, result)
        for band in (self.a < 85, self.a > 160):
            self.assertLess(cv2.absdiff(fixed, self.a)[band].mean(), .6)

    def test_entry_abstains_on_transient_motion_and_local_changes(self):
        a = self.a
        patch = a.copy()
        patch[:, :55] += 12
        cases = {
            "flash": [a + 10, a, a, a],
            "cut": [self.scene()] * 4,
            "later cut": [a + 6] * 3 + [self.scene()],
            "local": [patch] * 4,
            "fast pan": [pan(a, 19) + 7] * 4,
            "ramp": [a + i for i in (2, 4, 6, 8)],
            "slow ramp": [a + i for i in (2, 3, 4)],
            "contrast ramp": [cv2.convertScaleAbs(a, alpha=s, beta=122 * (1 - s))
                              for s in (1.05, 1.06, 1.07, 1.08)],
            "steady pan": [pan(a, i) for i in range(1, 5)],
            "zoom": [cv2.warpAffine(a, cv2.getRotationMatrix2D((72, 48), 0, s),
                                    (144, 96), borderMode=cv2.BORDER_REPLICATE)
                     for s in (.99, .98, .97, .96)],
            "soft focus": [cv2.GaussianBlur(a, (11, 11), 2)] * 4,
        }
        for label, frames in cases.items():
            with self.subTest(label):
                self.assertIsNone(fit_color([a] * len(frames), frames, temporal=True))

    def test_hold_out_conflict_and_insufficient_evidence(self):
        a = self.a
        for frames in ([a] * 5, [a + 1] * 5, [a + 7] * 2, [a + 40] * 4,
                       [a, a + 7, a + 7, a, a + 7, a + 7]):
            self.assertIsNone(fit_color([a] * len(frames), frames))
        clipped = a.copy()
        clipped[..., 0] = 255
        self.assertIsNone(fit_color([clipped] * 5, [clipped - 5] * 5))
