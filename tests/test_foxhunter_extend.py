"""Portable continuation graph: no model downloads or GPU required."""
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_foxhunter_extend import build  # noqa: E402


class FoxHunterExtendTests(unittest.TestCase):
    def setUp(self):
        self.w = json.loads(json.dumps(build()))
        self.nodes = {node["id"]: node for node in self.w["nodes"]}
        self.links = {edge[0]: edge for edge in self.w["links"]}

    def source(self, node, name):
        port = next(p for p in self.nodes[node]["inputs"] if p["name"] == name)
        return tuple(self.links[port["link"]][1:3])

    def test_serialization_and_layout(self):
        self.assertEqual(len(self.nodes), len(self.w["nodes"]))
        self.assertEqual(len(self.links), len(self.w["links"]))
        self.assertEqual(set(self.links), set(range(1, self.w["last_link_id"]+1)))
        for lid, a, i, b, j, typ in self.links.values():
            out, inp = self.nodes[a]["outputs"][i], self.nodes[b]["inputs"][j]
            self.assertEqual(out["links"].count(lid), 1)
            self.assertEqual(inp["link"], lid)
            self.assertEqual(typ, out["type"])
            self.assertIn(typ, inp["type"].split(","))
        boxes = []
        for node in self.nodes.values():
            x, y = node["pos"]
            w, h = node["size"]
            self.assertEqual(sum(gx <= x and gy <= y-30 and x+w <= gx+gw and y+h <= gy+gh
                                 for gx, gy, gw, gh in (g["bounding"] for g in self.w["groups"])), 1)
            for l, t, r, b in boxes:
                self.assertTrue(x+w <= l or x >= r or y+h <= t or y-30 >= b)
            boxes.append((x, y-30, x+w, y+h))

    def test_optional_identity_never_replaces_guide(self):
        self.assertEqual(self.nodes[1]["widgets_values"][0], "[]")
        self.assertEqual(self.nodes[6]["properties"]["h3_prompt_ide_mode"], "i2va")
        self.assertNotIn("<Picture 2>", self.nodes[6]["widgets_values"][0])
        self.assertEqual(self.source(36, "prompt"), (6, 0))
        self.assertEqual(self.source(36, "ref_images.ref_image_0"), (16, 0))
        self.assertEqual(self.source(36, "ref_images.ref_image_1"), (10, 0))
        self.assertEqual(self.source(16, "image"), (15, 0))
        self.assertEqual(self.source(15, "image"), (10, 9))
        self.assertEqual(self.source(37, "image"), (15, 0))
        self.assertEqual(self.nodes[37]["widgets_values"], [0])
        self.assertEqual(self.source(37, "positive"), (36, 0))
        self.assertEqual(self.source(38, "conditioning"), (37, 0))
        self.assertEqual(self.source(41, "guider"), (38, 0))
        self.assertEqual(self.source(41, "latent_image"), (36, 1))
        self.assertEqual(self.nodes[5]["widgets_values"], [42, "fixed"])
        self.assertEqual(sum(n["type"] == "SamplerCustomAdvanced" for n in self.nodes.values()), 1)
        self.assertEqual(self.source(52, "images"), (46, 0))
        self.assertEqual(self.source(52, "audio"), (51, 0))
        self.assertEqual(self.source(46, "image1"), (10, 9))
        self.assertEqual(self.source(44, "batch_index"), self.source(15, "length"))
        self.assertEqual(self.source(50, "start_index"), (28, 0))
        self.assertEqual(self.source(51, "audio1"), (31, 0))
        self.assertEqual(self.source(51, "audio2"), (50, 0))

    def test_actual_overlap_and_audio_timebase(self):
        # Only expressions created by our own Python builder; no imported workflow text.
        def calc(key, **args):
            expr = self.nodes[key]["widgets_values"][0]
            return eval(expr, {"__builtins__": {}, "round": round, "min": min, "max": max,
                               "floor": math.floor, "sqrt": math.sqrt}, args)

        for frames, request, actual in [(124, 1, 1), (124, 5, 5), (124, 22, 22), (124, 39, 39),
                                        (124, 56, 56), (3, 56, 1), (21, 39, 5), (23, 31, 22)]:
            n = calc(13, a=request, b=frames)
            self.assertEqual(n, actual)
            self.assertEqual(calc(14, a=frames, b=n)+n, frames)
            self.assertEqual(calc(34, a=n), n > 1)
            self.assertAlmostEqual(calc(32, a=frames, b=n)+calc(28, a=n), calc(27, a=frames))
            for seconds in range(4, 13):
                count = calc(26, a=seconds, b=n)
                self.assertEqual(count % 17, 5)
                self.assertLessEqual(count, 362)
                self.assertLessEqual(abs(count-n-seconds*24), 8)
                self.assertAlmostEqual(calc(47, a=count, b=n)*24, count-n)
        for w, h in [(512, 896), (1920, 1080), (768, 1344)]:
            size = [calc(k, a=w, b=h, c=0.5) for k in (24, 25)]
            self.assertTrue(all(v >= 32 and v % 32 == 0 for v in size))
            self.assertLess(math.prod(size), 550000)

    def test_uses_existing_weights(self):
        files = json.loads((ROOT / "manifests/foxhunter_models.json").read_text(encoding="utf-8"))["files"]
        for key in [18, 19, 21, 22, 23]:
            self.assertTrue(any(f["path"].endswith("/"+self.nodes[key]["widgets_values"][0]) for f in files))
        self.assertIn("build_foxhunter_extend.py", (ROOT / "scripts/entrypoint_foxhunter.sh").read_text())
        self.assertIn("build_extend()", (ROOT / "scripts/check_foxhunter_object_info.py").read_text())
