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
        for key in range(630, 637):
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
            self.assertEqual(encoder["images"], [key, 0])
            self.assertEqual(encoder["audio"], [key, 1])
            self.assertEqual(encoder["trim_to_audio"], [630, 0])
            self.assertFalse(self.nodes[mux]["widgets_values"]["pingpong"])
            self.assertEqual(self.nodes[mux]["widgets_values"]["loop_count"], 0)
        self.assertEqual(self.incoming(34)["frame_rate"], [170, 0])
