"""04 C adapter contracts without installing torch or either loop plugin."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_time import FoxHunterTimeDecode, FoxHunterTimeEncoder


class PerfectTimeContract(unittest.TestCase):
    def test_plugin_is_optional_until_c_runs(self):
        with patch.dict(sys.modules, {"foxhunter_time": None}):
            self.assertEqual(FoxHunterTimeEncoder.INPUT_TYPES(), {
                "required": {"model": ("MODEL",), "latent": ("LATENT",)}})
            self.assertEqual(FoxHunterTimeEncoder.RETURN_TYPES, ("MODEL", "LATENT"))
            self.assertEqual(FoxHunterTimeDecode.INPUT_TYPES(), {
                "required": {"samples": ("LATENT",), "vae": ("VAE",), "audio_vae": ("VAE",)}})
            self.assertEqual(FoxHunterTimeDecode.RETURN_TYPES, ("IMAGE", "AUDIO"))
            with self.assertRaisesRegex(RuntimeError, "04 C"):
                FoxHunterTimeEncoder().apply(object(), {})
            with self.assertRaisesRegex(RuntimeError, "04 C"):
                FoxHunterTimeDecode().decode({}, object(), object())

    def test_c_routes_both_encoder_outputs_and_decodes_one_lap_privately(self):
        private = Mock()
        encode = private.MiniMaxH3LoopTime.return_value.apply
        decode = private.MiniMaxH3LoopDecode.return_value.decode
        model, patched, latent, ring = object(), object(), {}, {"samples": object()}
        encode.return_value = (patched, ring, 153)
        samples, vae, audio_vae = {"samples": object()}, object(), object()
        decode.return_value = (object(), object())
        modules = {"foxhunter_time": Mock(comfyui_h3_loop_time=private),
                   "foxhunter_time.comfyui_h3_loop_time": private, "nodes": None}
        with patch.dict(sys.modules, modules):
            self.assertEqual(FoxHunterTimeEncoder().apply(model, latent), (patched, ring))
            encode.assert_called_once_with(model, latent, method="circular", references="in step")
            result = FoxHunterTimeDecode().decode(samples, vae, audio_vae)
            self.assertIs(result, decode.return_value)
            decode.assert_called_once_with(samples, vae, audio_vae, plays=1)
