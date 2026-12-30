"""04: serialized graph, single-branch execution, model plans and sequential A/B."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "custom_nodes")]
from build_foxhunter_perfect import build
from foxhunter_profiles import CHECKPOINTS, select
from foxhunter_compat import NODE_CLASS_MAPPINGS
from foxhunter_compat.sample2_batch import build_prompt, resolve_mode


class PerfectGraph(unittest.TestCase):
    def setUp(self):
        self.wf = build()
        self.nodes = {n["id"]: n for n in self.wf["nodes"]}
        self.api = {}
        for n in self.nodes.values():
            if n["type"] != "MarkdownNote":
                self.api[str(n["id"])] = {"class_type": n["type"], "inputs": {}}
        for lid, src, slot, dst, port, typ in self.wf["links"]:
            name = self.nodes[dst]["inputs"][port]["name"]
            self.api[str(dst)]["inputs"][name] = [str(src), slot]
        self.api["2"]["inputs"]["duration"] = "6.375 s"
        self.api["3"]["inputs"]["method"] = "A - AV Bridge"

    def test_serialized(self):
        self.assertEqual(len(self.wf["nodes"]), len(self.nodes))
        for lid, src, slot, dst, i, typ in self.wf["links"]:
            out = self.nodes[src]["outputs"][slot]
            port = self.nodes[dst]["inputs"][i]
            self.assertEqual((out["type"], port["type"], port["link"]), (typ, typ, lid))
            self.assertEqual(out["links"].count(lid), 1)
        for n in self.nodes.values():
            if n["type"].startswith("FoxHunter"):
                cls = NODE_CLASS_MAPPINGS[n["type"]]
                self.assertEqual(cls.RETURN_TYPES, tuple(p["type"] for p in n["outputs"]))
                schema = cls.INPUT_TYPES()
                ports = {**schema["required"], **schema.get("optional", {})}
                for port in n["inputs"]:
                    self.assertEqual(ports[port["name"]][0], port["type"])
            x, y = n["pos"]
            w, h = n["size"]
            self.assertEqual(sum(l <= x and y >= t and x+w <= l+gw and y+h <= t+gh
                                 for l,t,gw,gh in (g["bounding"] for g in self.wf["groups"])), 1)
            for other in self.nodes.values():
                if n["id"] != other["id"] and x == other["pos"][0] and y <= other["pos"][1]:
                    self.assertLess(y+h, other["pos"][1])

    def test_models_and_guidance(self):
        for name, checkpoint in CHECKPOINTS.items():
            files = {f["path"] for f in select("base", model=name)["files"]}
            for n in build(name)["nodes"]:
                folder = {"UNETLoader":"diffusion_models", "CLIPLoader":"text_encoders",
                          "VAELoader":"vae", "LoraLoaderModelOnly":"loras"}.get(n["type"])
                if folder:
                    self.assertIn(folder + "/" + n["widgets_values"][0], files)
                if n["type"] == "BasicScheduler":
                    self.assertEqual(n["widgets_values"][1], checkpoint.steps)
        def get(k, port):
            return self.api[str(k)]["inputs"][port]
        self.assertEqual(get(15, "conditioning"), ["14", 0])
        self.assertEqual(get(14, "positive"), ["37", 0])
        self.assertEqual(get(37, "conditioning"), ["13", 0])
        self.assertEqual(get(21, "conditioning"), ["37", 0])
        self.assertEqual(get(23, "latent_image"), ["20", 0])
        self.assertEqual(get(27, "length"), ["2", 3])
        self.assertEqual(get(29, "model"), ["28", 0])
        self.assertEqual(get(29, "conditioning"), ["37", 0])
        self.assertEqual(get(31, "latent_image"), ["27", 0])
        self.assertEqual(get(32, "samples"), ["31", 0])
        for key, i in ((34, 0), (36, 3)):
            self.assertEqual(get(key, "images"), ["35", i])
            self.assertEqual(get(key, "audio"), ["35", i+1])
            self.assertEqual(get(key, "frame_rate"), ["35", 2])

    def test_detail_and_reference(self):
        self.assertEqual(self.nodes[2]["widgets_values"][1], .5)
        self.assertEqual(self.nodes[7]["type"], "PixaromaLoraLoader")
        self.assertEqual(self.nodes[13]["widgets_values"][-1], "max")
        self.assertEqual(self.nodes[37]["widgets_values"], [True, 1.0])
        self.assertEqual(self.nodes[35]["widgets_values"], [True, False, True, True])
        preset = NODE_CLASS_MAPPINGS["FoxHunterLoopPreset"]
        self.assertEqual(self.nodes[39]["widgets_values"], [preset.STANDARD, True, .25])
        self.assertEqual(self.nodes[34]["widgets_values"]["crf"], 12)
        self.assertEqual(self.api["38"]["inputs"], {"model": ["41", 0], "conditioning": ["37", 0]})
        self.assertEqual(self.api["41"]["inputs"], {"model": ["8", 0], "enabled": ["39", 3]})
        self.assertEqual(self.nodes[40]["widgets_values"], [False])
        self.assertEqual(self.api["40"]["inputs"], {"model": ["8", 0]})
        for key in ("15", "16", "21", "22", "28"):
            self.assertEqual(self.api[key]["inputs"]["model"], ["40", 0])
        self.assertEqual(self.api["35"]["inputs"], {
            "images": ["33", 0], "audio": ["33", 1], "vae": ["10", 0], "audio_vae": ["11", 0],
            "noise": ["4", 0], "guider": ["38", 0], "sampler": ["12", 0], "sigmas": ["39", 0],
            "refine": ["39", 1], "compact": ["39", 2]})
        self.assertEqual(self.api["8"]["inputs"]["model"], ["7", 0])
        self.assertEqual(self.api["7"]["inputs"]["model"], ["6", 0])

    def test_lazy(self):
        selector = NODE_CLASS_MAPPINGS["FoxHunterPerfectSelect"]()
        for ab in ("a", "b"):
            method = ab.upper()
            self.assertEqual(selector.check_lazy_status(method, 192), [ab+"_images", ab+"_audio"])
            self.assertEqual(selector.check_lazy_status(method, 192, **{ab+"_images": 0, ab+"_audio": 0}), [])
        with self.assertRaises(ValueError):
            selector.check_lazy_status("B", 158)
        plan = NODE_CLASS_MAPPINGS["FoxHunterLoopPlan"]()
        image = type("Image", (), {"shape": (1,900,600,3), "__len__": lambda self: 1})()
        for preset in list(plan.LENGTHS)[:3]:
            w, h, a, b, text = plan.plan(image, preset, .35, "demo")
            self.assertEqual(a - 39, b - 5)
            self.assertLessEqual(w*h, 350000)
            self.assertTrue(h > w and not (h%32 or w%32))

    def test_changing_finish_does_not_invalidate_base_loop(self):
        # Cache identity for 33's upstream graph must not depend on 39.
        upstream = {"33"}
        for _ in self.nodes:
            upstream |= {str(src) for _, src, _, dst, _, _ in self.wf["links"] if str(dst) in upstream}
        self.assertFalse({"38", "39", "41"} & upstream)
        self.assertTrue({"23", "31", "40"} <= upstream)
        for mode in ("bridge", "circular"):
            api = build_prompt(self.api, "demo.png", "demo", "stem", mode=mode)
            for key in ("35", "39", "40", "41"):
                self.assertEqual(self.api[key], api[key])

    def test_batch(self):
        self.assertEqual(resolve_mode(self.api), "bridge")
        for mode in ("bridge", "circular"):
            api = build_prompt(self.api, "a.png", "hello", "stem", mode=mode)
            self.assertNotIn("36", api)
            self.assertEqual(api["1"]["inputs"]["image"], "a.png")
            self.assertEqual(api["2"]["inputs"]["prompt"], "hello")
            self.assertEqual(api["34"]["inputs"]["filename_prefix"], "stem_"+mode)
            self.assertEqual(resolve_mode(api), mode)
        self.assertNotIn("image", self.api["1"]["inputs"])
        self.api["2"]["inputs"]["duration"] = "5 s (A only)"
        with self.assertRaises(ValueError):
            resolve_mode(self.api, "compare")
