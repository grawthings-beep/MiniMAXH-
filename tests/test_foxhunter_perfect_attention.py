"""04 sparse opt-in stays independent of GPU packages on CI."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_attention import FoxHunterLoopAttention


class PerfectAttention(unittest.TestCase):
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
