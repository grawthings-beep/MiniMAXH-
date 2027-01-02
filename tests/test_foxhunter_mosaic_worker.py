"""Deterministic geometry + fail-closed checks; no real weights or credentials."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "custom_nodes"), str(ROOT / "scripts")]
from foxhunter_compat import mosaic, mosaic_detect, mosaic_sam, mosaic_worker
from foxhunter_compat.mosaic_track import Instance
import foxhunter_mosaic_models as weights


def item(x=8, y=8, n=7):
    return Instance("pussy", .92, x, y, np.ones((n, n), dtype=bool))


def frames(n=3):
    return np.arange(n*40*40*3, dtype=np.uint8).reshape(n, 40, 40, 3)


def detector(seq):
    return Mock(device="cpu", detect=Mock(side_effect=seq), local=Mock(return_value=None))


class MosaicWorkerTests(unittest.TestCase):
    def test_labels_and_restrictions(self):
        net = SimpleNamespace(names=["nipples", "pussy", "anus", "penis", "cross-section",
                                     "x-ray", "testicles"])
        instance = mosaic_detect.Detector(net, mosaic.Policy("Fast"), "cpu")
        self.assertEqual(instance.labels, {1: "pussy", 3: "penis", 6: "testicles"})
        with self.assertRaisesRegex(ValueError, "CUDA"):
            mosaic.Policy("Precision", device="cpu")
        self.assertEqual(mosaic.Policy(), mosaic.Policy("OFF", "JUST", .30, .50, 20, 3, "auto"))

    def test_yolo_pixels_not_boxes(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        masks = torch.zeros((1, 40, 40))
        masks[0, 5:20, 5:9] = 1
        masks[0, 16:20, 5:20] = 1
        boxes = [0]
        class Boxes(list):
            xyxy = torch.tensor([[5, 5, 20, 20]])
            cls = torch.tensor([0])
            conf = torch.tensor([.95])
        net = Mock(names=["pussy", "penis", "testicles"])
        net.predict.return_value = [SimpleNamespace(boxes=Boxes(boxes), masks=SimpleNamespace(data=masks))]
        instance = mosaic_detect.Detector(net, mosaic.Policy("Fast"), "cpu")
        rgb = frames()[0]
        original = rgb.copy()
        detection = instance.detect(rgb, 640)
        self.assertTrue(net.predict.call_args.kwargs["retina_masks"])
        mosaic_detect.render(rgb, detection, "JUST", 20)
        np.testing.assert_array_equal(original[6, 18], rgb[6, 18])
        np.testing.assert_array_equal(rgb[6, 7], rgb[18, 17])
        self.assertFalse(np.array_equal(rgb[6, 7], original[6, 7]))

    def test_no_detections_no_output(self):
        config = mosaic.Policy("Fast")
        with self.assertRaisesRegex(mosaic_worker.MosaicError, "ゼロ"):
            mosaic_worker.process(frames(), config, False, detector([[], [], []]), Mock())
        out = []
        with patch.object(mosaic, "_run", side_effect=RuntimeError("missing")):
            with self.assertRaisesRegex(RuntimeError, "missing"):
                mosaic.process_frames(frames(), 3, config, loop=False, emit=out.append)
        self.assertFalse(out)

    def test_fast_preserves_visible_and_interpolates_missing(self):
        rgb = frames()
        before = rgb.copy()
        no_sam = Mock(side_effect=AssertionError)
        report = mosaic_worker.process(rgb, mosaic.Policy("Fast"), False, detector(
            [[item(), item(28)], [item(28)], [item(), item(28)]]), no_sam)
        self.assertIn("輪郭補間 1", report)
        for x in (10, 30):
            self.assertFalse(np.array_equal(rgb[1, 10, x], before[1, 10, x]))
        np.testing.assert_array_equal(rgb[:, :, 20], before[:, :, 20])

    def test_sam_loop_and_drift(self):
        seed = item()
        track = {1: seed, 2: seed}
        kwargs = dict(model=None, frames=frames(), track=track, gaps={0: seed}, loop=True, ultra=True)
        with patch.object(mosaic_sam, "_propagate", return_value=track.items()) as fn:
            self.assertEqual(mosaic_sam.refine_track(**kwargs), {})
            self.assertEqual([call.args[2] for call in fn.call_args_list], [[2, 0, 1], [1, 0, 2]])
        with patch.object(mosaic_sam, "_propagate", return_value={**track, 0: item(n=18)}.items()):
            self.assertEqual(mosaic_sam.refine_track(**kwargs), {})
        with patch.object(mosaic_sam, "_propagate", return_value={**track, 0: seed}.items()):
            self.assertEqual(mosaic_sam.refine_track(**kwargs), {0: seed})

    def test_point_only_sam_populates_frame_cache(self):
        try:
            import torch
            from PIL import Image
        except ImportError:
            self.skipTest("torch/PIL not installed")
        from contextlib import nullcontext
        state = {"cached_frame_outputs": {}}
        model = Mock()
        model.init_state.return_value = state
        mask = np.zeros((40, 40), bool)
        mask[8:15, 8:15] = True

        def propagate(**kwargs):
            for i in range(3):
                if i in kwargs["inference_state"]["cached_frame_outputs"]:
                    yield i, {"out_obj_ids": [1], "out_binary_masks": [mask]}
        model.propagate_in_video.side_effect = propagate
        with patch.object(torch, "autocast", return_value=nullcontext()):
            result = list(mosaic_sam._propagate(model, frames(), [2, 1, 0], dict.fromkeys(range(3), item())))
        self.assertEqual([i for i, _ in result], [2, 1, 0])
        self.assertTrue(all(instance.box == (8, 8, 15, 15) for _, instance in result))
        self.assertEqual(state, {})
        self.assertEqual(model.add_prompt.call_args.kwargs["point_labels"].tolist(), [1, 0, 0, 0, 0])

    def test_ultra_local_success_skips_sam(self):
        det = detector([[item()], [], [item()]])
        det.local.return_value = item()
        no_sam = Mock(side_effect=AssertionError)
        report = mosaic_worker.process(frames(), mosaic.Policy("Ultra"), False, det, no_sam)
        self.assertIn("局所再検出 1", report)
        self.assertIn("輪郭補間 0", report)

    def test_precision_tracks_only_missed_frames(self):
        seed = item()
        det = detector([[seed], [], [seed]])
        with patch.object(mosaic_sam, "_propagate", return_value={0: seed, 1: seed}.items()) as sam:
            report = mosaic_worker.process(frames(), mosaic.Policy("Precision"), False, det, Mock())
        self.assertIn("SAM採用 1", report)
        det.release.assert_called_once()
        sam.assert_called_once()

    def test_worker_spool(self):
        def run(directory, config, policy):
            self.assertEqual(config["count"], 3)
            self.assertTrue(config["loop"])
            rgb = np.memmap(directory / "frames.rgb", dtype=np.uint8, mode="r+", shape=(3,40,40,3))
            rgb[0,0,0] = 42
            rgb.flush()
            return "ok"

        out = []
        with patch.object(mosaic, "_run", side_effect=run):
            mosaic.process_frames(frames(), 3, mosaic.Policy("Fast"), loop=True, emit=out.append)
        self.assertEqual(len(out), 3)
        np.testing.assert_array_equal(out[0][0,0], [42]*3)
        np.testing.assert_array_equal(out[-1], frames()[-1])

    def test_weights_pinned(self):
        item = weights.archive.load_spec(ROOT / "manifests/auto_mosaic.json")
        self.assertEqual(item["archive_member"], weights.YOLO)
        self.assertEqual(item["provides"][0], f"auto_mosaic/{weights.YOLO}")
        self.assertEqual(weights.SAM_SIZE, 3502755717)
        self.assertEqual(len(weights.SAM_REV), 40)
        self.assertEqual(len(weights.SAM_SHA256), 64)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"COMFYUI_MODEL_DIR": tmp,
                                                                            "CIVITAI_API_TOKEN": ""}):
            with self.assertRaisesRegex(RuntimeError, "CIVITAI_API_TOKEN"):
                weights.ensure("Fast")
