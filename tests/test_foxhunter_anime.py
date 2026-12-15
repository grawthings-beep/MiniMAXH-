import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "custom_nodes")]
from build_foxhunter_anime import build, FILES
from foxhunter_profiles import select, anime_variants, FL, REF, DMAD, TAE
from foxhunter_compat import NODE_CLASS_MAPPINGS
from download_foxhunter_models import download_groups


class AnimeStudio(unittest.TestCase):
    def test_profiles(self):
        for mode in ("all", "swap", "base"):
            self.assertEqual(anime_variants(mode), ())
            self.assertEqual(select(mode), select(mode, "off"))
            existing = {f["path"] for f in select(mode)["files"]}
            both = select(mode, "both")
            paths = {f["path"] for f in both["files"]}
            self.assertTrue(existing <= paths)
            self.assertEqual(len(paths), len(both["files"]))
            self.assertEqual(both["total_bytes"], sum(f["size"] for f in both["files"]))
        self.assertEqual(anime_variants("anime"), ("i2v",))
        for bad in ("off", "invalid"):
            with self.assertRaises(ValueError):
                select("anime", bad)
        for variant in ("i2v", "r2v", "both"):
            manifest = select("anime", variant)
            paths = {Path(f["path"]).name for f in manifest["files"]}
            self.assertFalse(any(f.get("auth") for f in manifest["files"]))
            self.assertEqual(FL in paths, variant != "r2v")
            self.assertEqual(REF in paths, variant != "i2v")
            direct = download_groups(manifest).get("ranges", {}).get("files", [])
            self.assertEqual({Path(f["path"]).name for f in direct}, {TAE, DMAD} if variant != "r2v" else set())
            self.assertTrue(all(f["verify_sha256"] and len(f["sha256"]) == 64 for f in direct))

    def test_graphs(self):
        for variant in FILES:
            g = json.loads(json.dumps(build(variant)))
            nodes = {n["id"]: n for n in g["nodes"]}
            self.assertEqual(len(nodes), len(g["nodes"]))
            paths = {f["path"] for f in select("anime", variant)["files"]}
            models = {"UNETLoader": "diffusion_models", "VAELoader": "vae", "CLIPLoader": "text_encoders",
                      "FastDeropeTAELoader": "vae_approx", "LoraLoaderModelOnly": "loras"}
            self.assertEqual(paths, {models[n["type"]] + "/" + n["widgets_values"][0]
                                     for n in nodes.values() if n["type"] in models})
            edges = {}
            for lid, a, i, b, j, typ in g["links"]:
                output, inp = nodes[a]["outputs"][i], nodes[b]["inputs"][j]
                self.assertIn(lid, output["links"])
                self.assertEqual((inp["link"], inp["type"], output["type"]), (lid, typ, typ))
                self.assertLess(nodes[a]["order"], nodes[b]["order"])
                edges[b, inp["name"]] = (a, i)
            self.assertEqual(len(edges), len(g["links"]))
            self.assertEqual(edges[31, "images"], (33, 0))
            self.assertEqual(edges[32, "images"], (48, 0))
            self.assertEqual(edges[31, "audio"], edges[32, "audio"])
            self.assertEqual(edges[29, "samples"], edges[33, "samples"])
            self.assertEqual(edges[7, "model"], (1, 0))
            self.assertEqual(nodes[12]["widgets_values"], ["simple", 20, 1.0])
            self.assertEqual(nodes[30]["widgets_values"][-1], "follow")
            self.assertNotIn("RIFE", json.dumps(g))
            if variant == "i2v":
                self.assertEqual(edges[8, "first_frame"], (45, 0))
                self.assertEqual(edges[47, "enhanced"], (36, 0))
                self.assertEqual(edges[47, "baseline"], (33, 0))
                self.assertEqual(edges[30, "images"], (47, 0))
                self.assertEqual(nodes[47]["widgets_values"], [False])
            else:
                self.assertEqual(edges[8, "ref_images.ref_image_0"], (45, 0))
                self.assertEqual(edges[30, "images"], (33, 0))
                self.assertNotIn(26, nodes)
            boxes = [gr["bounding"] for gr in g["groups"]]
            self.assertTrue(all(a[0]+a[2] < b[0] for a,b in zip(boxes, boxes[1:])))
            bottom = {}
            for n in g["nodes"]:
                x,y = n["pos"]
                w,h = n["size"]
                self.assertEqual(sum(u <= x and v <= y-30 and x+w <= u+p and y+h <= v+q
                                     for u,v,p,q in boxes), 1)
                self.assertLess(bottom.get(x, 0), y-30)
                bottom[x] = y+h

    def test_lazy_branch_and_size(self):
        switch = NODE_CLASS_MAPPINGS["FoxHunterDeropeSwitch"]()
        self.assertTrue(switch.INPUT_TYPES()["required"]["enhanced"][1]["lazy"])
        frame = SimpleNamespace(shape=(1, 1280, 720, 3))
        self.assertEqual(switch.check_lazy_status(False, frame), [])
        self.assertIs(switch.select(False, frame)[0], frame)
        self.assertEqual(switch.check_lazy_status(True, frame), ["enhanced"])
        changed = SimpleNamespace(shape=frame.shape)
        self.assertIs(switch.select(True, frame, changed)[0], changed)
        with self.assertRaises(ValueError):
            switch.select(True, frame, SimpleNamespace(shape=(2, 1280, 720, 3)))
        canvas = NODE_CLASS_MAPPINGS["FoxHunterAnimeCanvas"]()
        w,h,t = canvas.size(frame, 0.5, 5)
        self.assertEqual((w % 32, h % 32, t), (0, 0, 124))
        self.assertAlmostEqual(w/h, 720/1280, delta=0.02)
        self.assertEqual(canvas.size(frame, 0.5, 15)[2], 362)
