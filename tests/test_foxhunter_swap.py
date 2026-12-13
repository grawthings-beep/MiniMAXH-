"""BFS 1.1 wiring, asset isolation, guide handling and private optional LoRA."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "custom_nodes")]
from build_foxhunter_swap import build
from download_foxhunter_hf import download_lips
from foxhunter_compat import NODE_CLASS_MAPPINGS
from foxhunter_compat.extend import FF, inspect_source, run
from foxhunter_compat.swap import FoxHunterSwapPrompt, clip_window, prepare
from foxhunter_profiles import select, REF, DMD, BFS, LIPS


class Swap(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(select("base"), json.loads((ROOT/"manifests/foxhunter_models.json").read_text()))
        for mode, size in [("all", 62871884639), ("swap", 44837247675)]:
            manifest = select(mode)
            self.assertEqual(manifest["total_bytes"], size)
            paths = [m["path"] for m in manifest["files"]]
            self.assertEqual(len(paths), len(set(paths)))
            self.assertIn("diffusion_models/" + REF, paths)
            self.assertEqual(sum(m.get("auth") == "hf" for m in manifest["files"]), int(mode == "all"))
            for entry in manifest["files"]:
                self.assertRegex(entry["sha256"], "^[a-f0-9]{64}$")
                if entry["path"] in ("loras/" + DMD, "loras/" + BFS):
                    self.assertTrue(entry["verify_sha256"])
                    self.assertTrue(entry["source_url"].endswith(Path(entry["path"]).name))
        with self.assertRaises(ValueError):
            select("other")

    def test_graph(self):
        for optional in (False, True):
            wf = json.loads(json.dumps(build(optional)))
            nodes = {n["id"]: n for n in wf["nodes"]}
            edges = {}
            rects = []
            for n in nodes.values():
                x, y = n["pos"]
                w, h = n["size"]
                self.assertEqual(sum(u <= x and v <= y-30 and x+w <= u+a and y+h <= v+b
                                     for u,v,a,b in (g["bounding"] for g in wf["groups"])), 1)
                for left, top, right, bottom in rects:
                    self.assertTrue(x+w <= left or x >= right or y+h <= top or y-30 >= bottom)
                rects.append((x, y-30, x+w, y+h))
                if n["type"].startswith("FoxHunter"):
                    self.assertIn(n["type"], NODE_CLASS_MAPPINGS)
            for lid, a, i, b, j, typ in wf["links"]:
                self.assertIn(lid, nodes[a]["outputs"][i]["links"])
                port = nodes[b]["inputs"][j]
                self.assertEqual((port["link"], port["type"]), (lid, typ))
                edges[b, port["name"]] = (a, i)
            self.assertEqual(len(edges), len(wf["links"]))
            self.assertEqual(edges[15, "ref_images.ref_image_0"], (2, 0))
            self.assertEqual(edges[16, "image"], (3, 0))
            self.assertEqual(edges[16, "audio"], (3, 1))
            self.assertEqual(edges[17, "conditioning"], (16, 0))
            self.assertEqual(edges[17, "model"], (11 if optional else 10, 0))
            self.assertEqual(edges[19, "model"], edges[17, "model"])
            self.assertEqual(edges[24, "audio"], (3, 1))
            self.assertEqual(edges[23, "length"], (3, 5))
            self.assertEqual(edges[24, "images"], (23, 0))
            self.assertEqual(nodes[9]["widgets_values"], [DMD, 1])
            self.assertEqual(nodes[10]["widgets_values"], [BFS, 1])
            self.assertEqual(nodes[19]["widgets_values"], ["simple", 8, 1])
            self.assertEqual(11 in nodes, optional)
            if optional:
                self.assertEqual(nodes[11]["widgets_values"], [LIPS, 0])
            files = {m["path"] for m in select("swap")["files"]}
            for i, prefix in [(7,"diffusion_models"), (9,"loras"), (10,"loras"),
                              (12,"text_encoders"), (13,"vae"), (14,"vae")]:
                self.assertIn(prefix + "/" + nodes[i]["widgets_values"][0], files)

    def test_target(self):
        prompt, = FoxHunterSwapPrompt().compose("woman, blue hair", "the person on the left")
        self.assertTrue(prompt.startswith("body_swap: subject_definitions:"))
        for value in ("<Picture 1>", "<Subject 1>", "woman, blue hair", "the person on the left"):
            self.assertIn(value, prompt)
        self.assertNotIn("<Video 1>", prompt)

    def test_grid(self):
        for frames in range(5, 363):
            start, keep, length = clip_window(frames, 0, 0)
            self.assertEqual((start, keep, length % 17), (0, frames, 5))
            self.assertTrue(keep <= length <= min(keep+16, 362))
        self.assertEqual(clip_window(1200, 12.5, 5), (300, 120, 124))
        for args in [(363, 0, 0), (4, 0, 0), (60, 4, 1)]:
            with self.assertRaises(ValueError):
                clip_window(*args)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_real_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"input.mp4"
            run(FF + ["-f", "lavfi", "-i", "testsrc2=size=160x96:rate=24",
                      "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000",
                      "-t", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
            frames, audio, keep = prepare(inspect_source(path, 1), 1.5, 5, 0.3)
            self.assertEqual((keep, frames.shape, audio.shape), (120, (124, 96, 160, 3), (240000, 2)))
            self.assertGreater(abs(audio).mean(), 0.01)
            self.assertTrue(np.all(frames[120:] == frames[119]))
            self.assertFalse(np.all(frames[119] == frames[118]))

    def test_private_optional(self):
        fake = types.SimpleNamespace(hf_hub_url=lambda *a, **k: "url",
                                     get_hf_file_metadata=lambda *a, **k: types.SimpleNamespace(
                                         commit_hash="a"*40, etag="b"*64, size=123))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"huggingface_hub": fake}), \
                patch("download_foxhunter_hf.download") as dl:
            download_lips(Path(tmp), "dummy", 1, "0")
            dl.assert_not_called()
            download_lips(Path(tmp), "dummy", 1, "auto")
            item = dl.call_args.args[0]
            self.assertEqual(item["path"], "loras/"+LIPS)
            self.assertEqual(item["sha256"], "b"*64)
            self.assertEqual(item["source_revision"], "a"*40)
            download_lips(Path(tmp), "", 1, "auto")
            with self.assertRaises(RuntimeError):
                download_lips(Path(tmp), "", 1, "1")
