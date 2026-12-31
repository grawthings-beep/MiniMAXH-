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
from foxhunter_compat.join_quality import _audio, _local_color, _picture, _tracked, inspect_join


class JoinSignals(unittest.TestCase):
    def test_tracking_distinguishes_motion_from_a_color_shift(self):
        ref = np.random.default_rng(14).integers(35, 210, (96, 128, 3), np.uint8)
        shifted = np.roll(ref, 3, axis=1)
        shifted[:, :, 2] += 10
        delta, valid = _tracked(ref, shifted)
        self.assertGreater(valid.mean(), .6)
        np.testing.assert_allclose(np.median(delta[valid], axis=0), [0, 0, 10], atol=1)
        self.assertIsNone(_tracked(np.zeros_like(ref), shifted))

    def test_opposite_local_casts_at_constant_global_rgb(self):
        frames = np.full((31, 72, 96, 3), 220, np.uint8)
        frames[:, 12:36, 24:72] = [190, 145, 115]
        frames[:, 36:60, 24:72] = [42, 42, 42]
        frames[6:, 12:36, 24:72, 0] += 16
        frames[6:, 36:60, 24:72, 0] -= 16
        self.assertIn("色差 0.0", _picture(frames, 6, []))
        flags = []
        report = _local_color(frames, 6, flags)
        self.assertIn("局所色の急変", flags)
        self.assertIn("局所色（推定", report)
        self.assertIn("+0f 顔/肌 R+16・衣服/影 R-16", report)
        self.assertIn("背景/外周 R+0・中間調 R+16・ハイライト R+0", report)

    def test_small_opposite_tiles_drift_during_and_after_fade(self):
        frames = np.full((31, 72, 96, 3), 120, np.uint8)
        for step in range(25):
            cast = min(step * 2, 16) if step < 24 else 24
            frames[6 + step, 12:24, 16:32, 2] += cast
            frames[6 + step, 12:24, 64:80, 2] -= cast
        flags = []
        report = _local_color(frames, 6, flags)
        self.assertEqual(flags, ["色の戻り・ドリフト（+8f）", "色の戻り・ドリフト（+24f）"])
        self.assertRegex(report, r"\+8f .*中間調 R\+0.*タイル B[+-]16")
        self.assertRegex(report, r"\+24f .*タイル B[+-]24")

    def test_motion_lighting_ramp_and_short_clip(self):
        ref = np.full((72, 96, 3), 130, np.uint8)
        ref[10:58, :24] = [56, 73, 88]
        flags = []
        _local_color(np.stack([np.roll(ref, 4 * i, 1) for i in range(31)]), 6, flags)
        texture = np.random.default_rng(42).integers(0, 256, ref.shape, np.uint8)
        motion = _local_color(np.stack([np.roll(texture, i, 1) for i in range(31)]), 6, flags)
        self.assertIn("+24f 判定外（動き/領域不足）", motion)
        _local_color(np.stack([ref + i for i in range(31)]), 6, flags)
        short = _local_color(np.stack([ref] * 7), 6, flags)
        self.assertIn("+8f 判定外（短尺）", short)
        self.assertIn("+24f 判定外（短尺）", short)
        self.assertEqual(flags, [])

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
    def test_exact_second_includes_last_sample_and_preview_retains_709(self):
        tags = dict(color_space="bt709", color_range="tv",
                    color_primaries="bt709", color_transfer="bt709")
        src = SimpleNamespace(width=96, height=64, frames=2 * FPS, overlap=39, stream=tags)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                sys.modules, {"folder_paths": SimpleNamespace(get_temp_directory=lambda: tmp)}):
            movie = Path(tmp) / "tagged.mp4"
            # Opposite red shifts in the two halves begin exactly at +24f.
            vf = ("color=gray:s=96x64:r=24:d=4,"
                  "drawbox=x=0:w=48:t=fill:color=0xA08080:enable='gte(n,72)',"
                  "drawbox=x=48:w=48:t=fill:color=0x608080:enable='gte(n,72)',"
                  "setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=bt709")
            run(FF + ["-f", "lavfi", "-i", vf, "-f", "lavfi", "-i", "anullsrc=r=48000:d=4",
                      "-c:v", "libx264", "-bf", "0", "-c:a", "aac", str(movie)])
            report, preview = inspect_join(movie, src)
            self.assertIn("色の戻り・ドリフト（+24f）", report)
            self.assertRegex(report, r"\+24f .*タイル R[+-]\d+")
            self.assertNotIn("色の戻り・ドリフト（+8f）", report)
            video, _ = probe(Path(tmp) / preview["filename"])
            self.assertEqual({key: video.get(key) for key in tags}, tags)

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
            for section in (first, second):
                self.assertIn("+0f 顔/肌", section)
                self.assertIn("+8f 顔/肌", section)
                self.assertIn("+24f 顔/肌", section)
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
