"""00/01 auto RefMod selection; no ComfyUI, GPU or model files required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.linear_reference import apply_reference


def picture(height=60, width=42):
    return {"kind": "image", "latent": SimpleNamespace(shape=(1, 24, 1, height, width))}


class LinearReferenceTests(unittest.TestCase):
    def setUp(self):
        def inject(cond, mods, **options):
            (mod, weight), = mods
            block = {"kind": mod.kind, "refmod": True, "latent": mod.latent}
            return ([[emb, {**meta, "minimax_refs": meta["minimax_refs"] + [block]}]
                     for emb, meta in cond], None)

        self.apply = Mock(side_effect=inject)
        self.pool = Mock(side_effect=lambda z, t, h, w: object())
        apply_node = SimpleNamespace(__module__="refmod.nodes", execute=self.apply)
        plugin = SimpleNamespace(aspect_grid=Mock(return_value=(32, 22)),
                                 pool_latent=self.pool, H3RefMod=SimpleNamespace)
        nodes = SimpleNamespace(NODE_CLASS_MAPPINGS={"MiniMaxH3RefModApply": apply_node})
        patcher = patch.dict(sys.modules, {"nodes": nodes, "refmod.nodes": plugin})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_00_only_first_native_picture_preserves_all_media_and_metadata(self):
        first, second = picture(), picture(48, 48)
        refs = [first, second, {"kind": "video"}, {"kind": "audio"}]
        tags, embedding, guides = object(), object(), object()
        source = [[embedding, {"minimax_refs": refs, "minimax_token_tags": tags,
                               "minimax_keyframes": guides}]]
        out = apply_reference(source, 0.75, 0)
        self.pool.assert_called_once_with(first["latent"], 1, 32, 22)
        self.assertEqual(self.apply.call_args.kwargs, {"retention": 0.75, "max_total_tokens": 256})
        self.assertEqual(len(refs), 4)
        self.assertIs(out[0][0], embedding)
        self.assertIs(out[0][1]["minimax_token_tags"], tags)
        self.assertIs(out[0][1]["minimax_keyframes"], guides)
        augmented = out[0][1]["minimax_refs"]
        self.assertEqual(augmented[:-1], refs)
        self.assertTrue(augmented[-1]["refmod"])
        self.assertIs(apply_reference(out, 1.0, 0), out)
        self.apply.assert_called_once()

    def test_01_only_original_picture_not_motion_guide(self):
        guide, original = picture(32, 24), picture()
        refs = [guide, original, {"kind": "audio"}]
        source = [[None, {"minimax_refs": refs}]]
        out = apply_reference(source, 1.0, 1)
        self.pool.assert_called_once_with(original["latent"], 1, 32, 22)
        self.assertIs(out[0][1]["minimax_refs"][0], guide)
        self.assertIs(out[0][1]["minimax_refs"][1], original)
        self.assertTrue(out[0][1]["minimax_refs"][-1]["refmod"])

    def test_missing_original_manual_refmod_and_zero_are_true_bypasses(self):
        missing = [[None, {"minimax_refs": [picture(), {"kind": "video_audio"}]}]]
        manual = [[None, {"minimax_refs": [picture(), picture(), {"kind": "image", "refmod": True}]}]]
        with patch.dict(sys.modules, {"nodes": None}):
            for source, strength, index in (([], 1, 0), ([[None, {}]], 1, 0),
                                            (missing, 1, 1), (missing, 0, 0),
                                            (manual, 1, 0), (manual, 1, 1)):
                self.assertIs(apply_reference(source, strength, index), source)
        self.apply.assert_not_called()

    def test_scheduled_entries_do_not_share_different_character_latents(self):
        first, second = picture(), picture(48, 48)
        source = [[None, {"minimax_refs": [ref]}] for ref in (first, second)]
        out = apply_reference(source, 1.0, 0)
        self.assertEqual([c.args[0] for c in self.pool.call_args_list], [first["latent"], second["latent"]])
        self.assertIsNot(out[0][1]["minimax_refs"][-1]["latent"], out[1][1]["minimax_refs"][-1]["latent"])

    def test_invalid_values_and_damaged_native_latents_fail_clearly(self):
        source = [[None, {"minimax_refs": [picture()]}]]
        for strength, index in ((1.1, 0), (-0.1, 0), (1.0, -1)):
            with self.assertRaises(ValueError):
                apply_reference(source, strength, index)
        with self.assertRaisesRegex(ValueError, "image latent"):
            apply_reference([[None, {"minimax_refs": [{"kind": "image"}]}]], 1.0, 0)
