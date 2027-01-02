"""Real CPU FFmpeg round-trips; the detector is replaced by a visible solid fill."""
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "custom_nodes"), str(ROOT / "scripts")]
from build_foxhunter_mosaic import build
from foxhunter_compat import extend, mosaic
from foxhunter_compat.extend import FF, SPF, probe, run
from foxhunter_compat.mosaic_video import FoxHunterMosaicVideo, filter_file


class MosaicGraph(unittest.TestCase):
    def test_05_only_loads_an_mp4(self):
        graph = build()
        nodes = {n["id"]: n for n in graph["nodes"]}
        self.assertCountEqual([n["type"] for n in nodes.values()],
                              ["LoadVideo", "FoxHunterMosaicSettings", "MarkdownNote",
                               "FoxHunterMosaicVideo", "PreviewAny"])
        self.assertEqual(nodes[2]["widgets_values"], ["Fast", "JUST", .30, .50, 20, 3, "auto"])
        self.assertEqual(nodes[4]["widgets_values"], [False])
        self.assertEqual([link[1:] for link in graph["links"]], [
            [1, 0, 4, 0, "VIDEO"], [2, 0, 4, 1, "FOX_MOSAIC"], [4, 0, 5, 0, "STRING"]])
        self.assertEqual(list(nodes[2]["widgets_values_named"]), list(
            mosaic.FoxHunterMosaicSettings.INPUT_TYPES()["required"]))

    def test_guide_preview_hidden_when_active(self):
        node = extend.FoxHunterGuidePreview()
        with patch.dict(sys.modules, {"nodes": Mock()}) as modules:
            self.assertEqual(node.preview("pixels", mosaic.Policy("Fast")), {"ui": {"images": []}})
            modules["nodes"].PreviewImage.assert_not_called()
            modules["nodes"].PreviewImage.return_value.save_images.return_value = {"ui": {"images": []}}
            node.preview("pixels", mosaic.Policy())
            modules["nodes"].PreviewImage.assert_called_once()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
class MosaicVideo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"
        self.out = self.output / "FoxHunter"
        self.out.mkdir(parents=True)
        self.path = self.root / "入力 (1).mp4"
        self.video = SimpleNamespace(get_stream_source=lambda: str(self.path))
        self.policy = mosaic.Policy("Fast")

        def save_path(prefix, directory, *args):
            return str(self.out), Path(prefix).name, 7, "FoxHunter", prefix

        paths = SimpleNamespace(get_output_directory=lambda: str(self.output), get_save_image_path=save_path)
        self.enterContext(patch.dict(sys.modules, {"folder_paths": paths}))
        self.detector = self.enterContext(patch.object(mosaic, "process_frames", side_effect=self.paint))

    def paint(self, frames, count, config, *, loop, emit):
        self.assertIs(config, self.policy)
        self.assertIs(iter(frames), frames)
        for i, frame in enumerate(frames):
            self.assertEqual(frame.dtype, np.uint8)
            self.assertEqual(frame.shape, (64, 96, 3))
            emit(np.full_like(frame, [0, 240, 0]))
        self.assertEqual(i + 1, count)
        return f"processed={count}"

    def source(self, fps="24", *, audio=True, vfr=False):
        sound = ["-f", "lavfi", "-i", "sine=sample_rate=48000:frequency=440"] if audio else []
        jitter = ["-vf", "select=not(eq(n\\,8))", "-vsync", "vfr"] if vfr else []
        run(FF + ["-f", "lavfi", "-i", f"testsrc2=size=96x64:rate={fps}", *sound,
                  "-t", "2", *jitter, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                  "-colorspace", "bt709", "-c:a", "aac", str(self.path)])

    def assert_filtered(self, path, count):
        raw = run(FF + ["-i", str(path), "-map", "0:v:0", "-vsync", "0",
                        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        frames = np.frombuffer(raw, np.uint8).reshape(count, 64, 96, 3)
        self.assertGreater(frames[:, :, :, 1].min(), 220)

    def test_fractional_rate_b_frames_loop_and_bit_exact_audio(self):
        self.source("30000/1001")
        before = self.path.read_bytes()
        response = FoxHunterMosaicVideo().save(self.video, self.policy, loop=True)
        movie, = response["ui"]["images"]
        self.assertEqual(movie["filename"], "AutoMosaic_00007_.mp4")
        target = self.out / movie["filename"]
        self.assertEqual(before, self.path.read_bytes())
        self.assertTrue(self.detector.call_args.kwargs["loop"])
        self.assertIn("processed=60", response["result"][0])
        video, _ = probe(target)
        self.assertEqual(video["avg_frame_rate"], "30000/1001")
        self.assertEqual(video["color_space"], "bt709")
        self.assert_filtered(target, 60)

        def aac(path):
            return run(FF + ["-i", str(path), "-map", "0:a:0", "-c:a", "copy", "-f", "adts", "-"])

        self.assertEqual(aac(self.path), aac(target))

    def test_silent_remains_silent(self):
        self.source(audio=False)
        target = self.out / "out.mp4"
        filter_file(self.path, target, self.policy, loop=False)
        self.assertIsNone(probe(target)[1])
        self.assert_filtered(target, 48)

    def test_vfr_and_off_never_save(self):
        self.source(vfr=True)
        with self.assertRaisesRegex(ValueError, "VFR"):
            FoxHunterMosaicVideo().save(self.video, self.policy)
        with self.assertRaisesRegex(ValueError, "OFF"):
            FoxHunterMosaicVideo().save(self.video, mosaic.Policy())
        self.detector.assert_not_called()
        self.assertFalse(list(self.out.iterdir()))

    def append(self, policy, **kwargs):
        src = extend.inspect_source(self.path, 5)
        images = np.zeros((17, 64, 96, 3), np.float32)
        waveform = Mock()
        waveform.detach.return_value.float.return_value.cpu.return_value.numpy.return_value = np.zeros(
            (2, len(images) * SPF), np.float32)
        audio = {"sample_rate": 48000, "waveform": [waveform]}
        return extend.FoxHunterAppendVideo().save(src, images, audio, mosaic=policy, **kwargs)

    def test_01_full_join_filtered_before_preview_private_master_retained(self):
        self.source()
        preview = {"filename": "seam.mp4", "type": "temp"}
        with patch("foxhunter_compat.join_quality.inspect_join", return_value=("checked", preview)) as check:
            response = self.append(self.policy, check_join=True)
        movie, seam = response["ui"]["images"]
        self.assertEqual(movie["filename"], "Extend_Mosaic_00007_.mp4")
        self.assertIs(seam, preview)
        target = self.out / movie["filename"]
        self.assertEqual(list(self.out.iterdir()), [target])
        self.assertEqual(check.call_args.args[0], target)
        self.assert_filtered(target, 60)
        self.assertFalse(self.detector.call_args.kwargs["loop"])
        self.assertIn("processed=60", response["result"][0])
        name, = extend.private_sources()
        self.assertIn(name, response["result"][0])
        private = extend.private_directory() / name
        self.assertFalse(private.is_relative_to(self.output))
        master = extend.inspect_source(private, 5)
        self.assertEqual(master.frames, 60)
        tail, _ = extend.read_tail(master, 96, 64)
        self.assertLess(tail.max(), 6)
        self.assertEqual(master.stream["fox_anchor_end"], 48)
        with patch.dict(sys.modules, {"torch": Mock()}):
            node = extend.FoxHunterVideoTail()
            source, *_ = node.extract(self.video, 5, .65, private_source=name)
            self.assertEqual(source.path, private)
            with self.assertRaises(ValueError):
                node.extract(self.video, 5, .65, private_source="../" + name)

    def test_01_off_has_no_second_file_or_detector(self):
        self.source()
        self.append(mosaic.Policy())
        self.assertEqual(list(self.out.iterdir()), [self.out / "Extend_00007_.mp4"])
        self.assertFalse(extend.private_directory().exists())
        self.detector.assert_not_called()

    def test_01_failure_during_stream_leaves_no_public_or_private_video(self):
        self.source()

        def fail(frames, count, config, *, loop, emit):
            emit(next(frames))
            raise RuntimeError("detector failed")

        self.detector.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "detector failed"):
            self.append(self.policy)
        self.assertFalse(list(self.out.iterdir()))
        self.assertFalse(list(extend.private_directory().iterdir()))

    def test_05_missing_output_frames_never_published(self):
        self.source()
        self.detector.side_effect = lambda *args, **kwargs: "incomplete"
        with self.assertRaisesRegex(RuntimeError, "フレーム数"):
            FoxHunterMosaicVideo().save(self.video, self.policy)
        self.assertFalse(list(self.out.iterdir()))
