"""Independent limited-range bars: verify decoded pixels as well as frame tags."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.extend import (
    ENCODE, FF, FPS, RATE, SPF, _check_join_color, _video_encoding, inspect_source,
    join, probe, read_video, run,
)

TAGS = dict(color_space="bt709", color_range="tv", color_primaries="bt709", color_transfer="bt709")


class ColorPolicy(unittest.TestCase):
    def test_community_probe_retains_rotation_and_reference(self):
        video = {"codec_type": "video", "side_data_list": [{"rotation": 90}]}
        tags = {"description": "FoxHunter01 anchor_end=175"}
        data = {"streams": [video], "format": {"tags": tags}}
        with patch("foxhunter_compat.extend.run", return_value=json.dumps(data)) as call:
            stream, _ = probe("source.mov")
        args = call.call_args.args[0]
        self.assertIn("-show_streams", args)
        self.assertEqual(args[args.index("-show_entries")+1], "format_tags=description")
        self.assertEqual(stream["side_data_list"][0]["rotation"], 90)
        self.assertEqual(stream["fox_anchor_end"], 175)

    def test_other_matrices_full_range_and_partial_tags(self):
        with patch("foxhunter_compat.extend.run") as probe:
            for stream in ({}, dict(TAGS, color_range="pc"), dict(TAGS, color_space="smpte170m")):
                src = SimpleNamespace(stream=stream)
                self.assertEqual(_video_encoding(src), ("", ENCODE))
                _check_join_color(src, "unused", 5)
            src = SimpleNamespace(stream=dict(color_space="bt709", color_range="tv"))
            filters, args = _video_encoding(src)
            self.assertIn("out_color_matrix=bt709", filters)
            for field in ("color_primaries", "color_trc"):
                self.assertNotIn(field, filters)
                self.assertNotIn("-" + field, args)
            _check_join_color(src, "unused", 5)
            probe.assert_not_called()

    def test_missing_transfer_only_after_cut_is_rejected(self):
        frames = [dict(TAGS, best_effort_timestamp_time=str(i/FPS)) for i in range(7)]
        del frames[5]["color_transfer"]
        with patch("foxhunter_compat.extend.run", return_value=json.dumps({"frames": frames})):
            with self.assertRaisesRegex(RuntimeError, "5 .*BT.709"):
                _check_join_color(SimpleNamespace(stream=TAGS), "unused", 5)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class ColorJoin(unittest.TestCase):
    def test_same_rgb_normalized_then_copied_head(self):
        # Generate the head independently of FFmpeg's default RGB matrix.
        # FFmpeg 8.1 can lose just the last two frame tags inside a tagged MP4.
        bars = np.array([[0, 0, 0], [255, 255, 255], [230, 30, 20], [35, 210, 50],
                         [20, 50, 220], [203, 95, 128], [35, 23, 40], [120, 120, 120]])
        r, g, b = bars.T / 255.
        y = .2126*r + .7152*g + .0722*b
        planes = [16 + 219*y, 128 + 112*(b-y)/.9278, 128 + 112*(r-y)/.7874]
        raw = b"".join(np.tile(np.rint(p).astype(np.uint8).repeat(w), (2*w, 1)).tobytes()
                       for p, w in zip(planes, (32, 16, 16)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.mp4"
            yuv = Path(tmp) / "bars.yuv"
            yuv.write_bytes(raw * 43)
            run(FF + ["-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", "256x64",
                      "-framerate", str(FPS), "-i", str(yuv), "-vf",
                      "setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=bt709",
                      "-c:v", "libx264", "-bf", "2", str(path)])
            batch = np.broadcast_to(bars.repeat(32, axis=0).astype(np.float32) / 255, (48, 64, 256, 3))
            pcm = np.zeros((len(batch)*SPF, 2), np.float32)
            for copy in (False, True):
                src = inspect_source(path, 39)
                path = Path(tmp) / f"joined-{copy}.mp4"
                self.assertEqual(join(src, batch, pcm, RATE, path), copy)
                frames = json.loads(run([
                    "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "frame=" + ",".join(TAGS), "-of", "json", str(path)
                ]))["frames"]
                self.assertEqual(len(frames), src.frames + 9)
                for i, f in enumerate(frames):
                    self.assertEqual({k: f.get(k) for k in TAGS}, TAGS, i)
                movie = inspect_source(path, 39)
                pair = read_video(movie, 256, 64, count=2, end=src.frames+1)
                # Measure inside each stripe, away from subsampled edges.
                for frame in pair:
                    np.testing.assert_allclose(frame[32, 16::32], bars, atol=4)
                np.testing.assert_allclose(pair[0, 32, 16::32], pair[1, 32, 16::32], atol=2)
