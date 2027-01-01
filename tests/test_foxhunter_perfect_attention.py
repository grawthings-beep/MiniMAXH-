"""00/01/04 sparse opt-in stays independent of GPU packages on CI."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_attention import FoxHunterLoopAttention
from foxhunter_compat.perfect_sol2 import FoxHunterGenerationAttention, FoxHunterSeedAttention, _video_start
from foxhunter_compat.perfect_accel import FoxHunterFinishAttention, _middle
from foxhunter_compat.perfect_speed import FinishPolicy, FoxHunterLoopFinishPlan as Plan


class QualityRoutes(unittest.TestCase):
    def test_unavailable_device_and_conflicting_patches(self):
        for mode in (Plan.ACCELERATED, Plan.HYBRID):
            policy = FinishPolicy(mode, False, .25)
            for device, opts in [("cpu", {}), ("cuda", {"optimized_attention_override": object()}),
                                 ("cuda", {"patches_replace": {"dit": {("double_block", 7): object()}}})]:
                model = SimpleNamespace(load_device=SimpleNamespace(type=device),
                                        model_options={"transformer_options": opts})
                self.assertIs(FoxHunterFinishAttention().patch(model, policy)[0], model)

    def test_only_intermediate_steps_at_any_denoise(self):
        for sigma in (.02, .20, .25, .35, .50):
            self.assertEqual([_middle(sigma * s / 4, sigma) for s in (4, 3, 2, 1, 0)],
                             [False, True, True, False, False])

    def test_unmodified_legacy_modes(self):
        model = object()
        for mode, enabled in [(Plan.QUALITY, False), (Plan.STANDARD, True), (Plan.FAST, False)]:
            with patch.object(FoxHunterLoopAttention, "patch") as original:
                FoxHunterFinishAttention().patch(model, FinishPolicy(mode, enabled, .25))
                original.assert_called_once_with(model, enabled)


class PerfectAttention(unittest.TestCase):
    def test_seed_selector_skips_legacy_branch_when_sparse_is_selected(self):
        node = FoxHunterSeedAttention()
        self.assertTrue(node.INPUT_TYPES()["optional"]["legacy"][1]["lazy"])
        legacy = object()
        self.assertEqual(node.check_lazy_status("OFF", legacy=None), ["legacy"])
        self.assertEqual(node.check_lazy_status("OFF"), [])
        self.assertEqual(node.check_lazy_status("OFF", legacy=legacy), [])
        self.assertIs(node.patch(self.model, "OFF", 1.35, legacy)[0], legacy)
        self.assertIs(node.patch(self.model, "OFF", 1.35)[0], self.model)
        for method in ("Sol-Attn", "Sol-Attn2"):
            self.assertEqual(node.check_lazy_status(method, legacy=None), [])
            with patch.object(FoxHunterGenerationAttention, "patch", return_value=(self.clone,)) as route:
                self.assertIs(node.patch(self.model, method, 1.55, legacy)[0], self.clone)
                route.assert_called_once_with(self.model, method, 1.55)

    def test_generation_selector_and_guards(self):
        node = FoxHunterGenerationAttention()
        methods, options = node.INPUT_TYPES()["required"]["method"]
        self.assertEqual(methods, ["OFF", "Sol-Attn", "Sol-Attn2"])
        self.assertEqual(options["default"], "OFF")
        self.assertIs(node.patch(self.model, "OFF", 1.35)[0], self.model)
        self.assertIs(node.patch(self.model, "Sol-Attn", 1.35)[0], self.clone)
        self.options["optimized_attention_override"] = object()
        self.assertIs(node.patch(self.model, "Sol-Attn2", 1.35)[0], self.model)
        self.options.clear()
        self.device.type = "cpu"
        self.assertIs(node.patch(self.model, "Sol-Attn2", 1.35)[0], self.model)
        self.execute.assert_called_once()
        for beta in (-.1, float("nan"), 3.1):
            with self.assertRaises(ValueError):
                node.patch(self.model, "Sol-Attn2", beta)

    def test_raw_prefix_not_tile_count(self):
        n = 15266
        layout = SimpleNamespace(seq_len=n, segments=[
            (0, 38, "text"), (38, 899, "ref_img"), (899, 1131, "audio"), (1131, n, "video")])
        self.assertEqual(_video_start(layout, n), 1131)
        self.assertIsNone(_video_start(layout, n+1))
        self.assertIsNone(_video_start(None, n))
        layout.segments.pop()
        self.assertIsNone(_video_start(layout, n))
        self.assertIsNone(_video_start(SimpleNamespace(seq_len=100, segments=[(5, 100, "video")]), 100))

    def setUp(self):
        self.node = FoxHunterLoopAttention()
        self.options = {}
        self.device = SimpleNamespace(type="cuda")
        self.model = SimpleNamespace(model_options={"transformer_options": self.options},
                                     load_device=self.device)
        self.ck = SimpleNamespace(sol_attn_is_available=Mock(return_value=True))
        self.clone = object()
        self.execute = Mock(return_value=(self.clone,))
        core = SimpleNamespace(BlockSparseAttention=SimpleNamespace(execute=self.execute))
        modules = {"comfy_kitchen": self.ck, "comfy_extras": SimpleNamespace(),
                   "comfy_extras.nodes_sparse_attention": core}
        self.enterContext(patch.dict(sys.modules, modules))

    def test_disabled_or_no_kernel_never_modifies_model(self):
        self.assertIs(self.node.patch(self.model, False)[0], self.model)
        self.device.type = "cpu"
        self.assertIs(self.node.patch(self.model, True)[0], self.model)
        self.ck.sol_attn_is_available.assert_not_called()
        self.device.type = "cuda"
        self.ck.sol_attn_is_available.return_value = False
        self.assertIs(self.node.patch(self.model, True)[0], self.model)
        self.ck.sol_attn_is_available.assert_called_once_with(self.device)
        with patch.dict(sys.modules, {"comfy_extras.nodes_sparse_attention": None}):
            self.assertIs(self.node.patch(self.model, True)[0], self.model)
        self.execute.assert_not_called()

    def test_other_block_replacements_are_not_overwritten(self):
        self.options["patches_replace"] = {"dit": {("double_block", 0): object()}}
        self.assertIs(self.node.patch(self.model, True)[0], self.model)
        self.execute.assert_not_called()

    def test_preserve_conditioning_and_do_not_swallow_kernel_errors(self):
        self.assertIs(self.node.patch(self.model, True)[0], self.clone)
        opts = self.execute.call_args.kwargs
        self.assertEqual(opts["selection"]["selection"], "sol-attn")
        self.assertEqual(opts["sink_conditioning"], "exact_kv_and_rows")
        self.assertEqual((opts["start_percent"], opts["end_percent"]), (.2, 1.))
        self.execute.side_effect = RuntimeError("OOM")
        with self.assertRaisesRegex(RuntimeError, "OOM"):
            self.node.patch(self.model, True)
