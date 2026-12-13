import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "custom_nodes"))
from foxhunter_compat import NODE_CLASS_MAPPINGS, handoff, refine


class GraphTests(unittest.TestCase):
    def test_handoffs_and_refinement(self):
        g = json.loads((ROOT / "workflows/foxhunter_seed_hunter_v3.json").read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in g["nodes"]}
        links = {e[0]: e for e in g["links"]}
        for lid, a, i, b, j, typ in links.values():
            if a >= 618 or b >= 618 or lid == 80821:
                port = nodes[a]["outputs"][i]
                self.assertIn(lid, port["links"])
                self.assertEqual(nodes[b]["inputs"][j]["link"], lid)
                self.assertEqual(port["type"], typ)
                self.assertEqual(nodes[b]["inputs"][j]["type"], typ)
        for target, origin, slot in [(176,125,1), (187,133,1), (180,143,1), (189,135,0), (259,125,0)]:
            tap = nodes[links[nodes[target]["inputs"][0]["link"]][1]]
            self.assertIs(NODE_CLASS_MAPPINGS[tap["type"]], handoff.FoxHunterSaveTail)
            self.assertEqual(links[tap["inputs"][0]["link"]][1:3], [origin, slot])
        stage = next(s for s in g["definitions"]["subgraphs"] if s["id"] == nodes[135]["type"])
        inner = {n["id"]: n for n in stage["nodes"]}
        self.assertEqual(inner[30]["widgets_values"], ["euler"])
        self.assertEqual(inner[360]["type"], "FoxHunterRefineSigmas")
        self.assertEqual(inner[360]["widgets_values"], [4, .35])


class AV:
    def __init__(self, tensors):
        self.tensors = tensors


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "requires torch and safetensors")
class TensorTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        self.v = torch.randn(1, 24, 37, 4, 6)
        self.a = torch.randn(1, 32, 2, 207)
        self.empty = {"samples": AV([torch.zeros_like(self.v), torch.zeros_like(self.a)])}

    def test_tail_and_direct_mask(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(handoff, "directory", return_value=Path(tmp)):
            name = handoff.save_tail({"samples": AV([self.v, self.a])}, "Preview2")
            self.assertEqual(handoff.options(), ["MP4", name])
            self.assertEqual(handoff.read_tail(name, dimensions_only=True), (96, 64))
            with self.assertRaises(ValueError):
                handoff.read_tail("../" + name)
            context = SimpleNamespace(method="MASK_39", handoff=name)
            pos, result = handoff.FoxHunterMotionContext().apply_context(
                "keep", self.empty, None, None, None, context)
            self.assertEqual(pos, "keep")
            v, a = result["samples"].tensors
            vm, am = result["noise_mask"].tensors
            self.assertTrue(self.t.equal(v[:, :, :12], self.v[:, :, -12:]))
            self.assertTrue(self.t.equal(a[..., :65], self.a[..., -65:]))
            self.assertFalse(vm[:, :, :12].any() or am[..., :65].any())
            self.assertTrue(vm[:, :, 12:].all() and am[..., 65:].all())
            self.assertFalse(self.empty["samples"].tensors[0].any())
            self.assertFalse(v[:, :, 12:].any() or a[..., 65:].any())

    def test_silent_and_wrong_resolution(self):
        result = handoff.freeze_prefix(self.empty, self.v[:, :, -12:], None)
        self.assertTrue(result["noise_mask"].tensors[1].all())
        with self.assertRaises(ValueError):
            handoff.freeze_prefix(self.empty, self.v[:, :, -12:, :, :4], None)

    def test_schedule(self):
        schedule = refine.FoxHunterRefineSigmas().schedule
        s, = schedule(None, 4, .35)
        self.t.testing.assert_close(s, self.t.tensor([.35, .2625, .175, .0875, 0]))
        with self.assertRaises(ValueError):
            schedule(None, 2, .858)
