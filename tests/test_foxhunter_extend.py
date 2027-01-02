"""Long-form continuation graph: no model downloads or GPU required."""
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_foxhunter_extend import build  # noqa: E402
from foxhunter_checkpoints import CHECKPOINTS  # noqa: E402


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
        self.assertEqual(self.nodes[1]["type"], "LoadVideo")
        self.assertEqual(self.nodes[3]["widgets_values"][0], "[]")
        self.assertEqual(self.source(10, "references"), (3, 0))
        self.assertEqual(self.nodes[15]["type"], "FoxHunterVideoTail")
        self.assertEqual(self.nodes[15]["widgets_values"], [22, 0.65, "MASK_39", "MP4", "AUTO", "Load Video"])
        self.assertEqual(self.w["revision"], 11)
        self.assertEqual(self.nodes[68]["type"], "FoxHunterMosaicSettings")
        self.assertEqual(self.nodes[68]["widgets_values"], ["OFF", "JUST", .30, .50, 20, 3, "auto"])
        self.assertEqual(self.nodes[9]["type"], "FoxHunterGuidePreview")
        self.assertEqual(self.source(9, "mosaic"), (68, 0))
        self.assertEqual(self.source(52, "mosaic"), (68, 0))
        self.assertIn("階調補正", self.nodes[53]["widgets_values"][0])
        self.assertEqual(self.nodes[52]["widgets_values"], ["AUTO", True, True, True, True, "FIRST"])
        self.assertEqual(self.source(66, "source"), (52, 0))
        self.assertEqual(self.source(52, "samples"), (62, 0))
        self.assertEqual(self.source(15, "video"), (1, 0))
        self.assertEqual(self.nodes[6]["properties"]["h3_prompt_ide_mode"], "i2va")
        self.assertNotIn("<Picture 2>", self.nodes[6]["widgets_values"][0])
        self.assertEqual(self.source(36, "prompt"), (6, 0))
        self.assertEqual(self.source(36, "ref_images.ref_image_0"), (16, 0))
        self.assertEqual(self.source(36, "ref_images.ref_image_1"), (10, 0))
        self.assertEqual(self.source(16, "image"), (15, 1))
        self.assertEqual(self.source(37, "audio"), (15, 2))
        self.assertEqual(self.source(37, "image"), (15, 1))
        self.assertEqual(self.nodes[37]["type"], "FoxHunterMotionContext")
        self.assertEqual(self.source(37, "source"), (15, 0))
        self.assertEqual(self.source(37, "latent"), (36, 1))
        self.assertEqual(self.source(37, "positive"), (64, 0))
        self.assertEqual(self.source(64, "positive"), (36, 0))
        self.assertEqual(self.nodes[64]["widgets_values"], ["Picture 2"])
        self.assertEqual(self.source(38, "conditioning"), (37, 0))
        self.assertEqual(self.source(41, "guider"), (38, 0))
        self.assertEqual(self.source(41, "latent_image"), (37, 1))
        self.assertEqual(self.nodes[5]["widgets_values"], [42, "fixed"])
        self.assertEqual(sum(n["type"] == "SamplerCustomAdvanced" for n in self.nodes.values()), 2)
        self.assertEqual(self.nodes[52]["type"], "FoxHunterAppendVideo")
        self.assertEqual(self.source(52, "source"), (15, 0))
        self.assertEqual(self.source(52, "images"), (42, 0))
        self.assertEqual(self.source(52, "audio"), (43, 0))
        self.assertEqual(self.source(11, "image"), (15, 1))
        self.assertEqual(self.source(26, "values.b"), (15, 3))
        self.assertFalse(any(n["type"] in ("ImageBatch", "GetVideoComponents", "AudioConcat")
                             for n in self.nodes.values()))

    def test_generation_attention_only_affects_first_pass(self):
        self.assertEqual(self.nodes[67]["type"], "FoxHunterGenerationAttention")
        self.assertIn("本生成のみ", self.nodes[67]["title"])
        self.assertEqual(self.nodes[67]["widgets_values"], ["OFF", 1.35])
        self.assertEqual(self.source(67, "model"), (20, 0))
        self.assertEqual(self.source(38, "model"), (67, 0))
        self.assertEqual(self.source(40, "model"), (67, 0))
        self.assertEqual(self.source(41, "sigmas"), (40, 0))
        self.assertCountEqual([edge[3] for edge in self.links.values() if edge[1] == 67], [38, 40])
        for stage in (58, 60, 65):
            self.assertEqual(self.source(stage, "model"), (20, 0))

    def test_optional_voice_matches_00_without_forcing_guide_or_output_audio(self):
        seed = json.loads((ROOT / "workflows/foxhunter_seed_hunter_v3.json").read_text(encoding="utf-8"))

        def voice_routes(graph):
            nodes = {node["id"]: node for node in graph["nodes"]}
            routes = []
            for _, src, slot, dst, port, typ in graph["links"]:
                if nodes[src]["type"] != "MiniMaxH3ReferenceSplitter" or typ != "AUDIO":
                    continue
                name = nodes[src]["outputs"][slot]["name"]
                target = nodes[dst]["type"]
                if name.startswith("audio_") and target in ("H3PromptReferenceInputs", "MiniMaxH3ReferenceToVideo"):
                    routes.append((slot, name, target, nodes[dst]["inputs"][port]["name"]))
            return sorted(routes)

        expected = voice_routes(seed)
        self.assertEqual(len(expected), 6)
        for model in CHECKPOINTS:
            with self.subTest(model=model):
                self.assertEqual(voice_routes(build(model)), expected)
        self.assertEqual(self.source(6, "references"), (17, 0))
        self.assertEqual(self.source(17, "pictures.<Picture 1>"), (16, 0))
        self.assertEqual(self.source(17, "pictures.<Picture 2>"), (10, 0))
        self.assertEqual(self.source(36, "audio_vae"), (23, 0))
        self.assertNotIn("<Audio ", self.nodes[6]["widgets_values"][0])
        self.assertIn("<Audio 1>", self.nodes[8]["widgets_values"][0])
        for slot in range(12, 18):
            outputs = self.nodes[10]["outputs"][slot]["links"]
            self.assertEqual(sorted(self.links[i][3] for i in outputs), [] if slot < 15 else [17, 36])
        for stage in (37, 57):
            self.assertEqual(self.source(stage, "audio"), (15, 2))
        self.assertEqual(self.source(52, "audio"), (43, 0))

    def test_lazy_upscale_and_high_resolution_guide(self):
        self.assertEqual(self.nodes[54]["widgets_values"], [True, 1.6])
        self.assertEqual(self.nodes[55]["widgets_values"], ["LBH 2D", 1])
        self.assertEqual(self.nodes[59]["widgets_values"], ["euler"])
        self.assertEqual(self.nodes[60]["widgets_values"], [4, 0.35])
        for target, name, origin, slot in [
            (54,"source",15,0), (54,"guide",15,1), (56,"model",55,0), (56,"samples",41,0),
            (56,"width",54,0), (56,"height",54,1), (57,"positive",36,0), (57,"latent",56,0),
            (57,"source",15,0), (57,"audio",15,2), (58,"conditioning",57,0), (58,"model",20,0),
            (61,"latent_image",57,1), (61,"guider",58,0), (61,"noise",5,0), (61,"sampler",59,0),
            (61,"sigmas",60,0), (62,"run_refine",54,2), (62,"baseline",41,0), (62,"refined",65,0),
            (65,"legacy",61,0), (65,"baseline",41,0), (65,"positive",64,0), (65,"source",15,0),
            (65,"width",54,0), (65,"height",54,1), (65,"profile",63,0), (54,"profile",63,0),
            (42,"samples",62,0), (43,"samples",62,0), (52,"samples",62,0),
        ]:
            self.assertEqual(self.source(target, name), (origin, slot), (target, name))
        self.assertEqual(self.nodes[61]["outputs"][0]["links"], [
            next(i["link"] for i in self.nodes[65]["inputs"] if i["name"] == "legacy")])

    def test_actual_overlap_and_audio_timebase(self):
        # Only expressions created by our own Python builder; no imported workflow text.
        def calc(key, **args):
            expr = self.nodes[key]["widgets_values"][0]
            return eval(expr, {"__builtins__": {}, "round": round, "min": min, "max": max,
                               "floor": math.floor, "sqrt": math.sqrt}, args)

        for n in (1, 5, 22, 39, 56):
            for seconds in range(4, 13):
                count = calc(26, a=seconds, b=n)
                self.assertEqual(count % 17, 5)
                self.assertLessEqual(count, 362)
                self.assertLessEqual(abs(count-n-seconds*24), 8)

    def test_uses_existing_weights(self):
        files = json.loads((ROOT / "manifests/foxhunter_models.json").read_text(encoding="utf-8"))["files"]
        for key in [18, 19, 21, 22, 23]:
            self.assertTrue(any(f["path"].endswith("/"+self.nodes[key]["widgets_values"][0]) for f in files))
        for method in ("2d", "3d"):
            self.assertTrue(any(f["path"].endswith(f"minimax_h3_latent_upscaler_{method}_conv_v1_bf16.safetensors")
                                for f in files))
        self.assertIn("build_foxhunter_extend.py", (ROOT / "scripts/entrypoint_foxhunter.sh").read_text())
        self.assertIn("build_extend()", (ROOT / "scripts/check_foxhunter_object_info.py").read_text())
