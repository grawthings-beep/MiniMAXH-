"""04 RefMod adapter contract; the image build exercises the real plugin."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_reference import FoxHunterPerfectReference


def source(height=72, width=48):
    latent = SimpleNamespace(shape=(1, 24, 1, height, width))
    return [[None, {"minimax_refs": [{"kind": "image", "latent": latent}]}]]


class PerfectReferenceContract(unittest.TestCase):
    def setUp(self):
        self.node = FoxHunterPerfectReference()

    def test_disabled_or_zero_keeps_native_picture_without_plugin(self):
        native = source()
        with patch.dict(sys.modules, {"nodes": None}):
            for enabled, strength in ((False, 1.0), (True, 0.0)):
                self.assertIs(self.node.apply(native, enabled, strength)[0], native)

    def test_bad_source_or_strength_never_degrades_silently(self):
        for bad in ([], [[None, {}]], [[None, {"minimax_refs": [{"kind": "video"}]}]],
                    [[None, {"minimax_refs": [{"kind": "image"}]}]]):
            with self.assertRaises(ValueError):
                self.node.apply(bad, True, 1.0)
        with self.assertRaises(ValueError):
            self.node.apply(source(), True, 1.1)
        with patch.dict(sys.modules, {"nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={})}):
            with self.assertRaisesRegex(RuntimeError, "ComfyUI-MiniMaxH3Mod"):
                self.node.apply(source(), True, 1.0)

    def test_apply_uses_the_registered_plugin_and_only_the_native_latent(self):
        native = source()
        latent = native[0][1]["minimax_refs"][0]["latent"]
        injected = object()
        apply = SimpleNamespace(__module__="checkout.nodes", execute=Mock(return_value=(injected, object())))
        comfy = SimpleNamespace(NODE_CLASS_MAPPINGS={"MiniMaxH3RefModApply": apply})
        plugin = SimpleNamespace(aspect_grid=Mock(return_value=(32, 22)),
                                 pool_latent=Mock(return_value=object()), H3RefMod=SimpleNamespace)
        with patch.dict(sys.modules, {"nodes": comfy, "checkout.nodes": plugin}):
            result, = self.node.apply(native, True, 0.75)
        self.assertIs(result, injected)
        plugin.aspect_grid.assert_called_once_with(32, 32, 1.5)
        plugin.pool_latent.assert_called_once_with(latent, 1, 32, 22)
        args, kwargs = apply.execute.call_args
        self.assertIs(args[0], native)
        ((mod, weight),) = args[1]
        self.assertIs(mod.latent, plugin.pool_latent.return_value)
        self.assertEqual((mod.kind, mod.latent_h, mod.latent_w, weight), ("image", 32, 22, 1.0))
        self.assertEqual(kwargs, {"retention": 0.75, "max_total_tokens": 256})
