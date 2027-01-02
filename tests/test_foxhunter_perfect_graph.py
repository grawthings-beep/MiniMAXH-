"""04: serialized graph, single-branch execution, model plans and sequential A/B/C."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "custom_nodes")]
from build_foxhunter_perfect import build
from foxhunter_profiles import CHECKPOINTS, select
from foxhunter_compat import NODE_CLASS_MAPPINGS
from foxhunter_compat.sample2_batch import COMPARISONS, PERFECT, build_prompt, resolve_mode, run_batch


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
        self.api["50"]["inputs"] = dict(zip(
            NODE_CLASS_MAPPINGS["FoxHunterMosaicSettings"].INPUT_TYPES()["required"], self.nodes[50]["widgets_values"]))
        self.api["51"]["inputs"]["loop"] = self.nodes[51]["widgets_values"][0]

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
        self.assertEqual(self.nodes[3]["widgets_values"], [PERFECT["time"]])
        self.assertEqual(self.api["42"]["inputs"], {"model": ["40", 0], "latent": ["27", 0]})
        self.assertEqual(get(43, "conditioning"), ["37", 0])
        self.assertEqual(get(43, "model"), ["42", 0])
        self.assertEqual(get(44, "model"), ["42", 0])
        self.assertEqual(get(45, "latent_image"), ["42", 1])
        self.assertEqual(self.api["46"]["inputs"], {"samples": ["45", 0], "vae": ["10", 0], "audio_vae": ["11", 0]})
        self.assertEqual(get(33, "c_images"), ["46", 0])
        self.assertEqual(get(33, "c_audio"), ["46", 1])
        self.assertEqual(self.nodes[50]["widgets_values"], ["OFF", "JUST", .30, .50, 20, 3, "auto"])
        self.assertEqual(self.api["51"]["inputs"], {"images": ["35", 0], "mosaic": ["50", 0], "loop": True})
        self.assertEqual(get(53, "source"), ["51", 1])
        self.assertEqual(get(52, "images"), ["51", 0])
        self.assertFalse(self.nodes[35]["outputs"][3]["links"])
        for key, source in ((34, "51"), (36, "52")):
            self.assertEqual(get(key, "images"), [source, 0])
            self.assertEqual(get(key, "frame_rate"), ["35", 2])
        self.assertEqual(get(36, "audio"), ["35", 4])
        self.assertEqual(self.api["47"]["inputs"], {"images": ["51", 0], "audio": ["35", 1],
                                                    "fps": ["35", 2], "method": ["3", 0]})
        self.assertEqual(get(49, "source"), ["47", 0])
        self.assertEqual(self.nodes[48]["widgets_values"], ["1"])
        self.assertEqual(self.api["48"]["inputs"], {"images": ["51", 0], "audio": ["47", 1], "fps": ["35", 2]})
        self.assertEqual(get(34, "audio"), ["48", 0])
        self.assertEqual(get(34, "loop_count"), ["48", 1])

    def test_detail_and_reference(self):
        self.assertEqual(self.nodes[2]["widgets_values"][1], .5)
        self.assertEqual(self.nodes[7]["type"], "PixaromaLoraLoader")
        self.assertEqual(self.nodes[13]["widgets_values"][-1], "max")
        self.assertEqual(self.nodes[37]["widgets_values"], [True, 1.0])
        self.assertEqual(self.nodes[35]["widgets_values"], [True, False, True, True, False])
        self.assertEqual(self.nodes[39]["type"], "FoxHunterLoopFinishPlan")
        preset = NODE_CLASS_MAPPINGS[self.nodes[39]["type"]]
        self.assertEqual(self.nodes[39]["widgets_values"], [preset.STANDARD, True, .25])
        self.assertEqual(self.nodes[34]["widgets_values"]["crf"], 12)
        self.assertEqual(self.api["38"]["inputs"], {"model": ["41", 0], "conditioning": ["37", 0]})
        self.assertEqual(self.nodes[41]["type"], "FoxHunterFinishAttention")
        self.assertEqual(self.api["41"]["inputs"], {"model": ["8", 0], "policy": ["39", 3]})
        self.assertEqual(self.nodes[40]["type"], "FoxHunterGenerationAttention")
        self.assertEqual(self.nodes[40]["widgets_values"], ["OFF", 1.35])
        self.assertEqual(self.api["40"]["inputs"], {"model": ["8", 0]})
        for key in ("15", "16", "21", "22", "28"):
            self.assertEqual(self.api[key]["inputs"]["model"], ["40", 0])
        self.assertEqual(self.api["35"]["inputs"], {
            "images": ["33", 0], "audio": ["33", 1], "vae": ["10", 0], "audio_vae": ["11", 0],
            "noise": ["4", 0], "guider": ["38", 0], "sampler": ["12", 0], "sigmas": ["39", 0],
            "refine": ["39", 1], "compact": ["39", 2], "optimized": ["39", 4]})
        self.assertEqual(self.api["8"]["inputs"]["model"], ["7", 0])
        self.assertEqual(self.api["7"]["inputs"]["model"], ["6", 0])

    def test_lazy(self):
        selector = NODE_CLASS_MAPPINGS["FoxHunterPerfectSelect"]()
        for ab in ("a", "b", "c"):
            method = ab.upper()
            self.assertEqual(selector.check_lazy_status(method, 192), [ab+"_images", ab+"_audio"])
            self.assertEqual(selector.check_lazy_status(method, 192, **{ab+"_images": 0, ab+"_audio": 0}), [])
        with self.assertRaises(ValueError):
            selector.check_lazy_status("B", 158)
        with self.assertRaisesRegex(ValueError, "新しい04"):
            selector.check_lazy_status("C", 192, a_images=None, b_images=None)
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
        self.assertTrue({"23", "31", "40", "45"} <= upstream)
        for mode in PERFECT:
            api = build_prompt(self.api, "demo.png", "demo", "stem", mode=mode)
            for key in ("35", "39", "40", "41"):
                self.assertEqual(self.api[key], api[key])

    def test_batch(self):
        self.assertEqual(resolve_mode(self.api), "bridge")
        self.api["40"]["inputs"].update(method="Sol-Attn2", beta=1.35)
        self.api["50"]["inputs"].update(mode="Ultra", coverage_preset="SAFE", block_size=32)
        for mode in PERFECT:
            api = build_prompt(self.api, "a.png", "hello", "stem", mode=mode)
            self.assertEqual(api["40"]["inputs"], {"model": ["8", 0], "method": "Sol-Attn2", "beta": 1.35})
            self.assertNotIn("36", api)
            self.assertNotIn("52", api)
            self.assertEqual(api["50"], self.api["50"])
            self.assertEqual(api["51"], self.api["51"])
            for key in ("34", "47", "48"):
                self.assertEqual(api[key]["inputs"]["images"], ["51", 0])
            self.assertEqual(api["1"]["inputs"]["image"], "a.png")
            self.assertEqual(api["2"]["inputs"]["prompt"], "hello")
            self.assertEqual(api["34"]["inputs"]["filename_prefix"], "stem_"+mode)
            self.assertEqual(resolve_mode(api), mode)
        self.assertNotIn("image", self.api["1"]["inputs"])
        self.api["2"]["inputs"]["duration"] = "5 s (A only)"
        with self.assertRaises(ValueError):
            resolve_mode(self.api, "compare")

    def test_bypassed_filter_is_rejected_but_pre_mosaic_exports_are_supported(self):
        self.api["50"]["inputs"]["mode"] = "Fast"
        for key in ("34", "47", "48"):
            self.api[key]["inputs"]["images"] = ["35", 0]
        with self.assertRaisesRegex(ValueError, "モザイク"):
            build_prompt(self.api, "a.png", "hello", "stem")
        for key in ("50", "51", "52", "53"):
            del self.api[key]
        api = build_prompt(self.api, "a.png", "hello", "stem")
        self.assertEqual(api["34"]["inputs"]["images"], ["35", 0])

    def test_compare_sequential_delivery(self):
        self.api["48"]["inputs"]["plays"] = "5"
        self.api["50"]["inputs"]["mode"] = "Precision"
        self.api["4"]["inputs"]["noise_seed"] = 99
        for mode, order in (("compare_abc", ("bridge", "circular", "time")), ("compare_bc", ("circular", "time"))):
            posted, reports = [], []

            def request(base, path, data=None):
                if path == "/queue":
                    return {"queue_running": [], "queue_pending": []}
                if path == "/free":
                    return {}
                if path == "/prompt":
                    self.assertEqual(len(posted), len(reports))
                    posted.append(data["prompt"])
                    return {"prompt_id": "job"}
                self.assertEqual(path, "/history/job")
                return {"job": {"status": {"status_str": "success", "completed": True},
                                "outputs": {"34": {"gifs": [{"type": "output", "filename": "ok.mp4"}]},
                                            "49": {"text": ["[04 C] check"]},
                                            "53": {"text": ["AutoMosaic Precision · check"]}}}}

            rows = [dict(image="demo.png", prompt="test", mode=m) for m in COMPARISONS[mode]]
            run_batch(self.api, rows, "test", lambda i, s, d: reports.append(d) if s == "保存済み" else None,
                      request=request, mode=mode)
            self.assertEqual([resolve_mode(api) for api in posted], list(order))
            self.assertEqual(reports, ["ok.mp4\nAutoMosaic Precision · check\n[04 C] check"] * len(order))
            for api in posted:
                self.assertEqual(api["50"]["inputs"]["mode"], "Precision")
                self.assertEqual(api["34"]["inputs"]["images"], ["51", 0])
                self.assertEqual(api["48"]["inputs"]["plays"], "5")
                self.assertEqual(api["4"]["inputs"]["noise_seed"], 99)
                self.assertNotIn("36", api)

    def test_old_ab_export_does_not_queue_a_partial_comparison(self):
        self.api["33"]["inputs"].pop("c_images")
        self.assertEqual(resolve_mode(self.api, "compare"), "compare")
        with self.assertRaisesRegex(ValueError, "新しい04"):
            resolve_mode(self.api, "compare_abc")
