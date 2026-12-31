"""Real, CPU-only FFmpeg regression tests for repeated FoxHunter extension."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "custom_nodes"))
from foxhunter_compat.extend import FF, RATE, SPF, _join_audio, inspect_source, join, prepare_seam, probe, read_tail, run
from foxhunter_compat.extend_size import pick_size


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
class LongVideo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "前の動画 (1).mp4"

    def source(self, seconds, audio=True, fps=24):
        sound = ["-f", "lavfi", "-i", "sine=sample_rate=48000:frequency=440"] if audio else []
        run(FF + ["-f", "lavfi", "-i", f"testsrc2=size=96x64:rate={fps}", *sound, "-t", str(seconds),
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.path)])

    def test_tail_matches_original_frames_after_non_whole_second_seek(self):
        # A typical 5 s H3 render has 124 frames. The 39-frame guide starts
        # at frame 85 (3 s + 13 frames), not at a whole-second boundary.
        self.source(124 / 24)
        raw = run(FF + ["-i", str(self.path), "-map", "0:v:0",
                        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        original = np.frombuffer(raw, np.uint8).reshape(124, 64, 96, 3)
        for n in (1, 5, 22, 39, 56):
            with self.subTest(overlap=n):
                src = inspect_source(self.path, n)
                images, _ = read_tail(src, 96, 64)
                np.testing.assert_array_equal(images, original[-n:])

    def test_repeat_and_seam(self):
        self.source(61)
        path = self.path
        frames = 61*24
        for i, n in enumerate((22, 1, 56)):
            src = inspect_source(path, n)
            self.assertEqual(src.frames, frames)
            images, sound = read_tail(src, 96, 64)
            self.assertEqual(images.shape, (n, 64, 96, 3))
            if i == 0:
                self.assertEqual(sound.shape, (n * SPF, 2))
                self.assertGreater(abs(sound).mean(), 0.01)
            if n == 1:
                self.assertIsNone(sound)
            result = self.root / f"out{i}.mp4"
            # Red guide frames must never be appended. The new part is green.
            batch = np.zeros((n+119, 32, 64, 3), np.float32)
            batch[:n, :, :, 0] = 1
            batch[n:, :, :, 1] = 1
            pcm = np.zeros(((n+119)*SPF, 2), np.float32)
            pcm[n*SPF+2400:n*SPF+2880] = 0.6
            copied = join(src, batch, pcm, RATE, result)
            self.assertEqual(bool(copied), i > 0)
            video, audio = probe(result)
            self.assertEqual(video["fox_anchor_end"], 61 * 24)
            self.assertEqual(int(video["nb_frames"]), frames+119)
            self.assertAlmostEqual(float(audio["duration"]), (frames+119)/24, delta=0.002)
            raw = run(FF + ["-ss", str((frames-1)/24), "-i", str(result), "-frames:v", "2",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            pair = np.frombuffer(raw, np.uint8).reshape(2, 64, 96, 3)
            if i:
                np.testing.assert_array_equal(pair[0], images[-1])
            self.assertGreater(pair[1, :, :, 1].mean(), 245)
            raw = run(FF + ["-i", str(result), "-map", "0:a:0", "-ac", "1", "-f", "f32le", "-"])
            samples = np.frombuffer(raw, "<f4")[frames*SPF:]
            self.assertAlmostEqual(np.flatnonzero(samples > 0.3)[0], 2400, delta=10)
            frames += 119
            path = result
        self.assertFalse(list(self.root.glob(".extend-*")))

    def test_silent_and_short(self):
        self.source(0.5, audio=False, fps=48)
        src = inspect_source(self.path, 22)
        self.assertEqual((src.frames, src.overlap), (12, 5))
        images, sound = read_tail(src, 96, 64)
        self.assertIsNone(sound)
        target = self.root / "with_sound.mp4"
        join(src, np.zeros((24, 64, 96, 3)), np.zeros((44100, 2)), 44100, target)
        self.assertEqual(inspect_source(target, 22).frames, 31)
        with self.assertRaises(FileExistsError):
            join(src, np.tile(images, (2, 1, 1, 1)), np.zeros((10, 2)), 48000, target)

    def test_changed_source(self):
        self.source(20)
        src = inspect_source(self.path, 22)
        self.path.touch()
        with self.path.open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "変更"):
            join(src, None, None, RATE, self.root/"out.mp4")

    def test_optional_audio_probe_timeout_preserves_normal_mux(self):
        self.source(3)
        src = inspect_source(self.path, 22)
        pcm = np.zeros((RATE * 2, 2), np.float32)
        args = (src, self.root, pcm, RATE, 24 * SPF)
        original = _join_audio(*args, False)
        with patch("foxhunter_compat.extend.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 20)):
            fallback = _join_audio(*args, True)
        self.assertEqual(fallback[:2], original[:2])
        self.assertEqual(fallback[2]["status"], "skipped")

    def test_short_aac_then_late_sound_no_retiming_and_grid_carry(self):
        # Replicate the 175 + 136 frame case. Source ends before the frame
        # join; the continuation has silence on both sides of its guide end.
        run(FF + ["-f", "lavfi", "-i", "testsrc2=size=192x128:rate=24",
                  "-f", "lavfi", "-i", "sine=sample_rate=32000:frequency=440:duration=7.24",
                  "-t", str(175/24), "-c:v", "libx264", "-colorspace", "bt709",
                  "-color_trc", "bt709", "-color_primaries", "bt709", "-pix_fmt", "yuv420p",
                  "-c:a", "aac", str(self.path)])
        src = replace(inspect_source(self.path, 39), base_size=(96, 64))
        self.assertEqual(src.frames, 175)
        prior, _ = read_tail(src, 192, 128)
        frames = np.concatenate([prior, np.repeat(prior[-1:], 136, 0)]).astype(np.float32) / 255
        pcm = np.zeros((round(175*32000/24), 2), np.float32)
        pivot = 52000  # 39 frames at 32 kHz
        wave = np.arange(len(pcm) - pivot - 2496)
        pcm[pivot+2496:] = (.055 * np.sin(wave * (2*np.pi*390/32000)))[:, None]
        pcm[pivot+16000:pivot+16160] = .75
        for enable in (False, True):
            target = self.root / f"repair-{enable}.mp4"
            audit = {}
            join(src, frames, pcm, 32000, target, "AUTO", repair_audio=enable, audit=audit)
            self.assertEqual(audit["audio"]["status"], "repaired" if enable else "off")
            result = inspect_source(target, 39)
            self.assertEqual(result.frames, 311)
            self.assertEqual(result.stream["color_space"], "bt709")
            self.assertEqual(pick_size(target, 192, 128, .65), (96, 64, "01"))
            batch, _ = read_tail(result, 192, 128)
            self.assertLess(np.abs(batch[-1].astype(float) - prior[-1]).mean(), 5)
            raw = run(FF + ["-i", str(target), "-map", "0:a:0", "-ac", "1", "-f", "f32le", "-"])
            audio = np.frombuffer(raw, "<f4")
            cut = 175 * SPF
            self.assertAlmostEqual(np.flatnonzero(audio[cut:] > .3)[0], 24000, delta=12)
            rms = np.mean(audio[cut:cut+2400]**2)**.5
            if enable:
                self.assertGreater(rms, .002)
            else:
                self.assertLess(rms, .001)

    def test_cpu_seam_preserves_length_and_audio_even_with_earlier_cut(self):
        self.source(2, audio=False)
        src = inspect_source(self.path, 22)
        for mode in ("AUTO", "STRONG"):
            old, _ = read_tail(src, 96, 64)
            frames = np.concatenate([old, np.repeat(old[-1:], 24, axis=0)]).astype(np.float32)/255
            for i in range(18, len(frames)):
                frames[i] = np.minimum(1, frames[i] + min(i-17, 5)*0.017)
            plan, _ = prepare_seam(src, frames, mode)
            self.assertLess(plan.cut, 22)
            target = self.root / f"{mode}.mp4"
            pcm = np.zeros((46*SPF, 2), np.float32)
            pcm[23*SPF:23*SPF+480] = 0.6
            copied = join(src, frames, pcm, RATE, target, seam_mode=mode)
            self.assertEqual(copied, mode == "STRONG")
            expected = src.frames + 24
            data = run(FF + ["-i", str(target), "-map", "0:a:0", "-ac", "1", "-f", "f32le", "-"])
            samples = np.frombuffer(data, "<f4")
            # The second extension must preserve the first marker too.
            for boundary in {48, src.frames}:
                onset = np.flatnonzero(samples[boundary*SPF:] > 0.3)[0]
                self.assertAlmostEqual(onset, SPF, delta=10)
            src = inspect_source(target, 22)
            self.assertEqual(src.frames, expected)
