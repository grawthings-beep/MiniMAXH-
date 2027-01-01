"""04 stock H3 temporal work sharing, with CPU fixtures for the spatial nets."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import perfect_finish as pf
from foxhunter_compat.perfect_vae import encode_ring


class StockH3:
    clip_length = 17
    vae_ratio = 16
    vae_ratio_t = 4
    tokens_chunk_size = 5
    token_drop = 3
    token_overlap = 2
    frame_pre_padding = 3
    frame_overlap = 5
    noncausal = False


class VAE:
    def __init__(self):
        self.first_stage_model = StockH3()
        self.lengths = []
        self.decoded = []

    def encode(self, frames):
        import torch

        self.lengths.append(len(frames))
        # Each 17-frame clip is independent. The last five frames use
        # edge padding, which a naive wraparound latent slice would miss.
        values = frames[:, 0, 0, 0]
        clips = torch.cat((values, values[-1:].expand(12))).reshape(-1, 17)
        tokens = clips[:, ::4] + clips.mean(1, keepdim=True)
        return tokens.flatten()[:-3].reshape(1, 1, -1, 1, 1).expand(1, 24, -1, 1, 1)

    def decode(self, video):
        import torch

        self.decoded.append(video)
        # Every kept 17-frame block must still see all seven input tokens.
        clips = video[0, 0, :, 0, 0].unfold(0, 7, 5)
        body = clips.mean(1).repeat_interleave(17)
        out = torch.cat((body, clips[-1, -1].expand(5)))
        return out.view(1, -1, 1, 1, 1).expand(1, -1, 32, 32, 3)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch required")
class PerfectVAETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        modules = patch.dict(sys.modules, {
            "comfy.ldm.minimax.vae": SimpleNamespace(MiniMaxH3VideoVAE=StockH3),
            "comfy.sd": SimpleNamespace(VAE=VAE),
        })
        modules.start()
        cls.addClassCleanup(modules.stop)

    def test_full_lbh_and_detail_inputs_and_final_pixels_are_identical(self):
        import torch

        def process(optimized):
            vae = VAE()
            inputs = []

            def upscale(z, w, h):
                inputs.append(z)
                return z.expand(-1, -1, -1, 2, 2)

            def detail(highs, slices):
                inputs.extend(highs)
                # Depend on the entire context, including the tail.
                return [x + x.mean(dim=2, keepdim=True) for x in highs]

            output = pf._upscale_loop(frames, vae, upscale, detail, compact, optimized)
            return output, inputs, vae

        for n in (17, 102, 120, 153, 204, 255, 306, 324, 357):
            frames = (torch.arange(n) / (5 * n)).view(n, 1, 1, 1).expand(n, 16, 16, 3)
            for compact in (False, True):
                with self.subTest(n=n, compact=compact):
                    original, before, regular = process(False)
                    output, after, fast = process(True)
                    self.assertTrue(torch.equal(output, original))
                    self.assertEqual(len(before), len(after))
                    for a, b in zip(before, after):
                        self.assertTrue(torch.equal(a, b))
                    windows = pf.window_plan(n, compact)
                    self.assertEqual(regular.lengths, [length for _, length, _ in windows])
                    expected = regular.lengths if n % 17 else [kept - 17 + 5 for _, _, kept in windows]
                    self.assertEqual(fast.lengths, expected)
                    self.assertEqual(len(fast.decoded), len(windows))
                    for a, b in zip(regular.decoded, fast.decoded):
                        self.assertTrue(torch.equal(a if n % 17 else a[:, :, :-5], b))
                        if not n % 17:
                            self.assertTrue(b.is_contiguous())

    def test_unknown_or_changed_codec_and_window_layout_fall_back(self):
        import torch

        images = torch.zeros(102, 16, 16, 3)
        plan = pf.window_plan(102)
        for key, value in (("noncausal", True), ("token_overlap", 0), ("clip_length", 16)):
            vae = VAE()
            setattr(vae.first_stage_model, key, value)
            self.assertIsNone(encode_ring(images, vae, plan))
            self.assertEqual(vae.lengths, [])
        vae = VAE()
        self.assertIsNone(encode_ring(images, vae, plan[:1]))
        self.assertIsNone(encode_ring(images, vae, plan[::-1]))
        self.assertIsNone(encode_ring(images, type("Wrapper", (VAE,), {})(), plan))
        vae.first_stage_model = type("Other", (StockH3,), {})()
        self.assertIsNone(encode_ring(images, vae, plan))
        with patch.object(VAE, "encode", return_value=torch.empty(1, 24, 5, 1, 1)):
            self.assertIsNone(encode_ring(images, VAE(), plan))

    def test_new_option_is_opt_in(self):
        import torch

        node = pf.FoxHunterPerfectFinish()
        self.assertFalse(node.INPUT_TYPES()["optional"]["optimized"][1]["default"])
        images = torch.zeros(102, 16, 16, 3)
        audio = {"sample_rate": 24000, "waveform": torch.zeros(1, 2, 102000)}
        with patch.object(pf, "_lbh_x2", return_value=images) as lbh:
            node.finish(images, audio, None)
            self.assertEqual(lbh.call_args.kwargs, {"compact": False})
            node.finish(images, audio, None, optimized=True)
            self.assertTrue(lbh.call_args.kwargs["optimized"])
