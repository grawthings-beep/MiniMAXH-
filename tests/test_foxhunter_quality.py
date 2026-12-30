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
from foxhunter_compat import NODE_CLASS_MAPPINGS, handoff, refine, extend


class GraphTests(unittest.TestCase):
    def test_linear_quality_controls_and_branch_isolation(self):
        from foxhunter_compat.linear import double_size
        panel = NODE_CLASS_MAPPINGS["FoxHunterLinearProfile"]()
        hq, = panel.settings(True, 1., 2.6, True)
        legacy, = panel.settings(False, 1., 2.6, True)
        loop, = panel.settings(True, 1., 2.6, True, loop=True)
        self.assertFalse(loop.enabled)
        finish = NODE_CLASS_MAPPINGS["FoxHunterLinearFinish"]()
        self.assertNotIn("legacy", finish.check_lazy_status(hq))
        self.assertEqual(finish.check_lazy_status(legacy), ["legacy"])
        self.assertEqual(finish.check_lazy_status(loop, legacy="complete"), [])
        self.assertEqual(finish.finish(legacy, "done", None, None, None, None, None), ("done",))
        self.assertEqual(double_size(672, 960, hq.max_mp), (1344, 1920))
        plan = extend.FoxHunterExtendPlan().plan
        src = SimpleNamespace(width=1344, height=1920)
        guide = SimpleNamespace(shape=(39, 960, 672, 3))
        self.assertEqual(plan(src, guide, True, 1.6, hq), (1344, 1920, True))
        self.assertEqual(plan(src, guide, True, 1.6, legacy), (1056, 1504, True))
        self.assertEqual(plan(src, guide, False, 1.6, hq), (672, 960, False))

    def test_source_sized_pass_and_lazy_bypass(self):
        plan = NODE_CLASS_MAPPINGS["FoxHunterExtendPlan"]().plan
        switch = NODE_CLASS_MAPPINGS["FoxHunterExtendSelect"]()
        self.assertTrue(switch.INPUT_TYPES()["required"]["refined"][1]["lazy"])
        guide = SimpleNamespace(shape=(39, 1024, 576, 3))
        src = SimpleNamespace(width=896, height=1632)
        self.assertEqual(plan(src, guide, True, 1.6), (896, 1632, True))
        self.assertEqual(plan(src, guide, False, 1.6), (576, 1024, False))
        self.assertEqual(plan(src, guide, True, 0.4), (576, 1024, False))
        full = SimpleNamespace(shape=(39, 1632, 896, 3))
        self.assertEqual(plan(src, full, True, 1.6), (896, 1632, False))
        w, h, active = plan(SimpleNamespace(width=2160, height=3840), guide, True, 1.6)
        self.assertTrue(active and w % 32 == h % 32 == 0 and w*h < 1_700_000)
        self.assertEqual(switch.check_lazy_status(False, guide), [])
        self.assertEqual(switch.check_lazy_status(True, guide), ["refined"])
        self.assertIs(switch.select(False, guide)[0], guide)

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
        for target, origin, slot in [(176,125,1), (187,133,1), (180,143,1), (189,639,0), (259,125,0)]:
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

    def test_refined_latent_keeps_time_and_high_res_handoff(self):
        context = handoff.FoxHunterRefineContext()
        high = {"samples": AV([self.t.randn(1, 24, 37, 8, 12), self.a]), "noise_mask": "stale"}
        gate = extend.FoxHunterExtendSelect()
        self.assertIs(gate.select(True, self.empty, high)[0], high)
        with self.assertRaises(ValueError):
            gate.select(True, self.empty, {"samples": AV([self.v[:, :, :-1], self.a])})
        with tempfile.TemporaryDirectory() as tmp, patch.object(handoff, "directory", return_value=Path(tmp)):
            name = handoff.save_tail(high, "Final")
            source = SimpleNamespace(method="MASK_39", handoff=name)
            with patch.object(extend, "read_video", side_effect=AssertionError("expected direct handoff")):
                _, result = context.refine_context("keep", high, None, None, source)
            self.assertTrue(self.t.equal(result["samples"].tensors[0][:, :, :12],
                                         high["samples"].tensors[0][:, :, -12:]))
            self.assertEqual(result["noise_mask"].tensors[0].shape[-2:], (8, 12))
            self.assertFalse(result["noise_mask"].tensors[1][..., :65].any())
            self.assertEqual(high["noise_mask"], "stale")

    def test_final_handoff_does_not_force_full_size_first_pass(self):
        import numpy as np
        src = extend.Source(Path("unused.mp4"), (), 896, 1632, 124, 39, False, 0., {})
        video = SimpleNamespace(get_stream_source=lambda: src.path)
        def tail(source, width, height):
            self.assertEqual((width, height), (576, 1056))
            return np.zeros((39, height, width, 3), np.uint8), None
        with patch.object(extend, "inspect_source", return_value=src), \
                patch.object(handoff, "read_tail", return_value=(896, 1632)), \
                patch.object(extend, "read_tail", side_effect=tail):
            source, guide, _, _ = extend.FoxHunterVideoTail().extract(video, 22, .6, "MASK_39", "Final")
        self.assertEqual(source.handoff, "Final")
        self.assertEqual(extend.FoxHunterExtendPlan().plan(source, guide, True, 1.6), (896, 1632, True))
        # Small stand-ins for the two canvases demonstrate the first-pass
        # fallback without allocating two full-size AV tensors.
        h3 = SimpleNamespace(_encode_ref_audio=None)
        high = self.t.zeros(1, 24, 12, 8, 12)
        with patch.dict(sys.modules, {"comfy_extras": SimpleNamespace(), "comfy_extras.nodes_minimax_h3": h3}), \
                patch.object(handoff, "read_tail", return_value=(high, self.a[..., :65])):
            vae = SimpleNamespace(encode=lambda image: self.v[:, :, :12])
            _, out = handoff.FoxHunterMotionContext().apply_context("p", self.empty, vae, None, guide, source)
            self.assertTrue(self.t.equal(out["samples"].tensors[0][:, :, :12], self.v[:, :, :12]))
            self.assertTrue(out["noise_mask"].tensors[1].all())

    def test_refine_rebuilds_mask_and_guide_from_original_tail(self):
        import numpy as np
        calls = []
        def encode(image):
            calls.append(tuple(image.shape))
            return self.v[:, :, :12]
        def guide(positive, latent, index, vae, audio_vae, image, audio):
            self.assertEqual(index, 0)
            self.assertNotIn("noise_mask", latent)
            vae.encode(image)
            return (positive + " guided",)
        h3 = SimpleNamespace(MiniMaxH3AddGuide=SimpleNamespace(execute=guide),
                             _encode_ref_audio=lambda vae, audio: (self.a[..., :65], None))
        context = handoff.FoxHunterRefineContext()
        vae = SimpleNamespace(encode=encode)
        with patch.dict(sys.modules, {"comfy_extras": SimpleNamespace(), "comfy_extras.nodes_minimax_h3": h3}):
            for method, count in (("GUIDE", 22), ("MASK_39", 39)):
                source = SimpleNamespace(method=method, handoff="MP4", overlap=count, frames=1345)
                pixels = np.zeros((count, 64, 96, 3), dtype=np.uint8)
                with patch.object(extend, "read_video", return_value=pixels) as read:
                    pos, out = context.refine_context("base", dict(self.empty, noise_mask="old"),
                                                      vae, None, source, audio={})
                    read.assert_called_once_with(source, 96, 64, count=count, end=1345)
                self.assertEqual(calls[-1], (count, 64, 96, 3))
                if method == "GUIDE":
                    self.assertEqual(pos, "base guided")
                else:
                    self.assertFalse(out["noise_mask"].tensors[0][:, :, :12].any())
                    self.assertFalse(out["noise_mask"].tensors[1][..., :65].any())
