"""The 01 audio bridge must preserve the video clock and source channels."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.seam_audio import repair_gap


class AudioRepair(unittest.TestCase):
    def test_short_source_and_late_generated_track(self):
        # Source audio ends 28 ms early; new sound starts 78 ms after the
        # frame join. The boundary itself has no click, only a quiet floor.
        ms = 48
        cut = 31265
        start, stop = cut - 28 * ms, cut + 78 * ms
        pcm = np.random.default_rng(83).normal(0, .009, (60251, 2)).astype(np.float32)
        pcm[start:stop] *= .01
        pcm[stop:stop + 12 * ms] = [.21, -.19]
        pcm[stop + 160 * ms] = [.94, -.02]
        pcm.flags.writeable = False
        result, info = repair_gap(pcm, cut)
        self.assertEqual(info, {"status": "repaired", "gap_ms": 106.})
        self.assertEqual(result.shape, pcm.shape)
        self.assertEqual(result.dtype, pcm.dtype)
        np.testing.assert_array_equal(result[:start - 4 * ms], pcm[:start - 4 * ms])
        np.testing.assert_array_equal(result[stop + 8 * ms:], pcm[stop + 8 * ms:])
        self.assertLess(np.max(np.abs(result[stop] - result[stop - 1])), .06)
        # Every 5 ms of the former hole has quiet ambience, no new peaks.
        rms = np.sqrt(np.mean(result[start:stop - ms].reshape(-1, 5 * ms, 2) ** 2, axis=1))
        self.assertGreater(rms.min(), .003)
        self.assertLess(rms.max(), .013)
        self.assertLessEqual(np.abs(result).max(), np.abs(pcm).max())
        replay, info = repair_gap(result, cut)
        self.assertEqual(info["status"], "unchanged")
        np.testing.assert_array_equal(replay, result)

    def test_late_or_early_gap_and_phase_preservation(self):
        for rate in (32000, 44100, 48000):
            ms = round(rate / 1000)
            for delta in (-36, 0, 2):
                with self.subTest(rate=rate, delta=delta):
                    cut = 300 * ms
                    wave = np.sin(np.arange(cut * 2) * 2 * np.pi * 277 / rate).astype(np.float32)
                    pcm = np.column_stack((wave, -wave)) * .1
                    start = cut + delta * ms
                    pcm[start:start + 36 * ms] = 0
                    out, info = repair_gap(pcm, cut, rate)
                    self.assertEqual(info["status"], "repaired")
                    self.assertAlmostEqual(info["gap_ms"], 36., delta=1.)
                    np.testing.assert_array_equal(out[:, 0], -out[:, 1])
                    self.assertGreater(np.std(out[start:start + 36 * ms]), .003)

    def test_undamaged_audio_silence_and_nonjoin_gaps_are_unchanged(self):
        cut = 24000
        ms = 48
        original = np.random.default_rng(11).normal(0, .02, (2 * cut, 2)).astype(np.float32)
        for begin, end in ((0, 0), (-4, 3), (-100, 120), (-150, -20),
                           (10, 120), (-500, 0), (0, 500), (-500, 500)):
            pcm = original.copy()
            pcm[cut + begin * ms:cut + end * ms] = 0
            out, info = repair_gap(pcm, cut)
            self.assertEqual(info["status"], "unchanged")
            np.testing.assert_array_equal(out, pcm)
        # Silence in only one channel must not mask healthy sound in the other.
        original[cut - 50 * ms:cut + 50 * ms, 1] = 0
        np.testing.assert_array_equal(repair_gap(original, cut)[0], original)

    def test_short_windows_and_lone_transients(self):
        for length in (0, 15, 2000, 30000):
            pcm = np.zeros((length, 2), np.float32)
            cut = length // 2
            if length > 960:
                pcm[cut - 480] = 1
                pcm[cut + 480] = 1
            np.testing.assert_array_equal(repair_gap(pcm, cut)[0], pcm)
