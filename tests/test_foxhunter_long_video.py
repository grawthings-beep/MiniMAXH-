"""Real, CPU-only FFmpeg regression tests for repeated FoxHunter extension."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "custom_nodes"))
from foxhunter_compat.extend import FF, RATE, SPF, inspect_source, join, probe, read_tail, run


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
