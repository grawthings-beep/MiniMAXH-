"""Linear join checks use delivered pixels and AAC, not ComfyUI tensors."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.extend import FF, FPS, RATE, SPF, probe, run
from foxhunter_compat.join_quality import _audio, _picture, inspect_join


class JoinSignals(unittest.TestCase):
    def test_direction_speed_color_and_short_source(self):
        pixels = np.random.default_rng(42).integers(0, 256, (64, 96, 3), np.uint8)
        movie = np.stack([np.roll(pixels, i, 1) for i in range(10)])
        flags = []
        self.assertIn("向き差", _picture(movie, 5, flags))
        self.assertEqual(flags, [])
        self.assertIn("短尺", _picture(movie, 1, flags))
        self.assertEqual(flags, [])
        movie[5:] = [np.roll(pixels, i, 1) for i in range(3, -2, -1)]
        _picture(movie, 5, flags)
        self.assertIn("急な方向転換", flags)
        movie[5] = movie[4]
        _picture(movie, 5, flags)
        self.assertIn("急な速度変化", flags)
        self.assertIn("一瞬の停止", flags)
        movie[:5], movie[5:] = [200, 0, 0], [0, 102, 0]  # almost identical luma
        _picture(movie, 5, flags)
        self.assertIn("色の急変", flags)

    def test_stereo_audio(self):
        pcm = np.zeros((RATE, 2), np.float32)
        flags = []
        _audio(pcm, 12, flags)
        self.assertEqual(flags, [])
        pcm[RATE // 2] = [.6, -.6]
        _audio(pcm, 12, flags)
        self.assertIn("クリック音", flags)
        pcm[:] = .05
        pcm[RATE // 2 - 240:RATE // 2 + 240, 1] = 0
        _audio(pcm, 12, flags)
        self.assertIn("音切れの可能性", flags)

    def test_missing_samples_are_not_reported_as_a_clean_join(self):
        flags = []
        _picture(np.zeros((4, 32, 32, 3), np.uint8), 4, flags)
        _audio(np.zeros((SPF, 2), np.float32), 1, flags)
        self.assertEqual(flags, ["映像不足", "音声不足"])

    def test_failure_does_not_invalidate_saved_movie(self):
        src = SimpleNamespace(width=96, height=64, frames=124, overlap=39)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                sys.modules, {"folder_paths": SimpleNamespace(get_temp_directory=lambda: tmp)}), patch(
                "foxhunter_compat.join_quality._run", side_effect=subprocess.TimeoutExpired("ffmpeg", 20)):
            report, preview = inspect_join("missing.mp4", src)
            self.assertIn("検査を省略", report)
            self.assertIsNone(preview)
            self.assertFalse(list(Path(tmp).iterdir()))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class EncodedJoin(unittest.TestCase):
    def test_distinct_splice_and_audio_clock_with_bounded_preview(self):
        # Neither boundary lands on a whole second; the clip starts long
        # before the inspection window, and FFmpeg must seek accurately.
        src = SimpleNamespace(width=96, height=64, frames=24 * 20 + 5, overlap=39)
        splice = src.frames - 7
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                sys.modules, {"folder_paths": SimpleNamespace(get_temp_directory=lambda: tmp)}):
            movie = Path(tmp) / "完成動画 (1).mp4"
            duration = 24
            vf = f"color=black:s=96x64:r=24:d={duration},drawbox=t=fill:color=white:enable='gte(n,{splice})'"
            tone = np.sin(np.arange(RATE * duration) * (2 * np.pi / 80)) * .1
            tone[src.frames * SPF:] = 0
            audio = Path(tmp) / "audio.pcm"
            tone.astype("<f4").tofile(audio)
            run(FF + ["-f", "lavfi", "-i", vf, "-f", "f32le", "-ar", str(RATE), "-ac", "1",
                      "-i", str(audio), "-c:v", "libx264", "-bf", "0", "-c:a", "aac", str(movie)])
            saved = movie.read_bytes()
            report, preview = inspect_join(movie, src, src.overlap - 7)
            first, second = report.split("新規動作・音声接続")
            self.assertIn(f"映像切替 {splice / FPS:.3f}秒", first)
            self.assertIn("プレビュー 1.917秒", first)
            self.assertIn("色の急変", first)
            self.assertNotIn("音量の急変", first)
            self.assertIn("プレビュー 2.208秒", second)
            self.assertIn("音量の急変", second)
            self.assertNotIn("色の急変", second)
            self.assertEqual(preview["type"], "temp")
            video, sound = probe(Path(tmp) / preview["filename"])
            self.assertEqual(int(video["nb_frames"]), 4 * FPS)
            self.assertAlmostEqual(float(sound["duration"]), 4, delta=.04)
            fixed, _ = inspect_join(movie, src, None)
            self.assertEqual(fixed.count("音声段差"), 1)
            self.assertIn("切替・新規動作 20.208秒", fixed)
            self.assertEqual(movie.read_bytes(), saved)
