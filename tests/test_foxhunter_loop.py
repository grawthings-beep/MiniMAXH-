"""00 Seamless Loop: ordinary path isolation and serialized ComfyUI graph."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "custom_nodes"))
from foxhunter_compat import NODE_CLASS_MAPPINGS


class LoopGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = json.loads((ROOT / "workflows/foxhunter_seed_hunter_v3.json").read_text("utf-8"))
        cls.nodes = {n["id"]: n for n in workflow["nodes"]}
        cls.links = {e[0]: e for e in workflow["links"]}
        cls.groups = workflow["extra"]["pixaromaGroups"]

    def incoming(self, key):
        return {p["name"]: self.links[p["link"]][1:3] for p in self.nodes[key]["inputs"] if p["link"]}

    def test_disabled_uses_existing_path_and_skips_vae(self):
        toggle = NODE_CLASS_MAPPINGS["FoxHunterLoopToggle"]()
        self.assertEqual(toggle.toggle(*self.nodes[630]["widgets_values"]), (False,))
        self.assertEqual(toggle.toggle(True), (True,))
        guide = NODE_CLASS_MAPPINGS["FoxHunterLoopGuide"]()
        inputs = dict(latent=None, vae=None, image=None, normal=None)
        self.assertEqual(guide.check_lazy_status(False, **inputs), ["normal"])
        self.assertEqual(guide.check_lazy_status(False, latent=None, vae=None, image=None), [])
        self.assertEqual(set(guide.check_lazy_status(True, **inputs)), {"image", "latent", "vae"})
        self.assertEqual(guide.guide("base", None, None, False, normal="manual"), ("manual",))
        self.assertEqual(guide.guide("base", None, None, False), ("base",))
        with self.assertRaisesRegex(ValueError, "Picture 1"):
            guide.guide("base", None, None, True)
        with self.assertRaisesRegex(ValueError, "Continuation"):
            guide.guide([[None, {"minimax_keyframes": [{}]}]], None, None, True, SimpleNamespace(shape=(1, 64, 96, 3)))

    def test_registered_ports_and_all_loop_links(self):
        for key in (*range(630, 637), *range(642, 648)):
            node = self.nodes[key]
            cls = NODE_CLASS_MAPPINGS[node["type"]]
            schema = cls.INPUT_TYPES()
            ports = dict(schema["required"], **schema.get("optional", {}))
            self.assertEqual(cls.RETURN_TYPES, tuple(p["type"] for p in node["outputs"]))
            for port in node["inputs"]:
                self.assertEqual(port["type"], ports[port["name"]][0])
                self.assertIn(port["link"], self.links)
            for out in node["outputs"]:
                for lid in out["links"]:
                    self.assertEqual(self.links[lid][1], key)
        for lid, src, slot, dst, index, typ in self.links.values():
            if max(src, dst) < 630:
                continue
            out = self.nodes[src]["outputs"][slot]
            port = self.nodes[dst]["inputs"][index]
            self.assertEqual(out["links"].count(lid), 1)
            self.assertEqual(port["link"], lid)
            self.assertEqual((port["type"], out["type"]), (typ, typ))

    def test_preview_and_upscale_each_use_their_own_latent(self):
        first, final = self.incoming(631), self.incoming(632)
        self.assertEqual(first["normal"], [279, 0])
        self.assertNotIn("normal", final)
        for inputs in first, final:
            self.assertEqual(inputs["positive"], [459, 0])
            self.assertEqual(inputs["image"], [417, 0])
            self.assertEqual(inputs["vae"], [171, 0])
            self.assertEqual(inputs["enabled"], [630, 0])
        for sampler in (125, 133, 143):
            self.assertEqual(self.incoming(sampler)["conditioning"], [631, 0])
            self.assertEqual(self.incoming(sampler)["latent_image"], first["latent"])
        self.assertEqual(self.incoming(135)["positive"], [632, 0])
        self.assertEqual(self.incoming(135)["samples"], final["latent"])
        self.assertEqual(final["latent"], [604, 0])

    def test_independent_finalize_once_and_no_audio_padding(self):
        for mux, key, image, sound, clock in (
            (34, 633, 165, 338, 170), (18, 634, 176, 177, 169),
            (134, 635, 187, 188, 169), (144, 636, 180, 181, 169),
        ):
            self.assertEqual(self.incoming(key), {
                "images": [image, 0], "audio": [sound, 0], "fps": [clock, 0], "enabled": [630, 0]})
            encoder = self.incoming(mux)
            self.assertEqual(encoder["images"], [key + 10, 0])
            self.assertEqual(self.incoming(key + 10), {
                "images": [key, 0], "mosaic": [642, 0], "loop": [630, 0]})
            self.assertEqual(encoder["audio"], [key, 1])
            self.assertEqual(encoder["trim_to_audio"], [630, 0])
            self.assertFalse(self.nodes[mux]["widgets_values"]["pingpong"])
            self.assertEqual(self.nodes[mux]["widgets_values"]["loop_count"], 0)
        self.assertEqual(self.incoming(34)["frame_rate"], [170, 0])

    def test_shared_mosaic_after_final_selection_and_before_still_extraction(self):
        self.assertEqual(self.nodes[642]["widgets_values"], ["OFF", "JUST", .30, .50, 20, 3, "auto"])
        self.assertEqual(self.incoming(649), {"source": [643, 1]})
        self.assertEqual(self.incoming(270), {"any_01": [189, 0], "any_02": [259, 0]})
        self.assertEqual(self.incoming(341)["any_02"], [270, 0])
        self.assertEqual(self.incoming(615)["images"], [341, 0])
        self.assertEqual(self.incoming(165)["images"], [615, 0])
        self.assertEqual(self.incoming(647), {"images": [611, 0], "mosaic": [642, 0], "loop": [630, 0]})
        for select, save in ((602, 581), (603, 580)):
            self.assertEqual(self.incoming(select)["image"], [647, 0])
            self.assertEqual(self.incoming(save)["images"], [select, 0])
            self.assertEqual(self.nodes[647]["mode"], self.nodes[save]["mode"])
        # The final filter must not be bypassed with the upscaler. Other
        # filters stay inside the preview/still switches that control them.
        for key, title in ((643, "Final Upscale Pass (STAGE 2)"), (644, "#1 / Single Pass"),
                           (645, "#2"), (646, "#3"), (647, "[Option] Save First & Last Frames")):
            group = next(g for g in self.groups if g["title"] == title)
            # Pixaroma uses the visual center, including the 30px title bar.
            node = self.nodes[key]
            x = node["pos"][0] + node["size"][0] / 2
            y = node["pos"][1] - 15 + (0 if node["flags"]["collapsed"] else node["size"][1] / 2)
            inside = group["x"] <= x < group["x"] + group["w"] and group["y"] <= y < group["y"] + group["h"]
            self.assertEqual(inside, key != 643)
