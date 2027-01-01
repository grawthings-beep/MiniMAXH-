"""04 detail: keep joint sampling, skip only the unused outputs."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import perfect_detail as pd


class AV:
    def __init__(self, tensors):
        self.tensors = tensors


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class PerfectSampler(unittest.TestCase):
    def setUp(self):
        import torch as t

        self.t = t
        self.addCleanup(t.set_num_threads, t.get_num_threads())
        t.set_num_threads(1)
        self.interrupt = Mock()
        self.preview = Mock()
        self.legacy = Mock()
        self.utils = SimpleNamespace(PROGRESS_BAR_ENABLED=True)
        mm = SimpleNamespace(throw_exception_if_processing_interrupted=self.interrupt)
        self.enterContext(patch.dict(sys.modules, {
            "comfy": SimpleNamespace(model_management=mm),
            "comfy.model_management": mm,
            "comfy.nested_tensor": SimpleNamespace(NestedTensor=AV),
            "comfy.utils": self.utils,
            "latent_preview": SimpleNamespace(prepare_callback=self.preview),
            "comfy_extras.nodes_custom_sampler": SimpleNamespace(SamplerCustomAdvanced=self.legacy),
        }))
        # Two overlapping windows across frame zero of a 120-frame cycle.
        self.windows = [(-17, 22), (0, 22)]
        self.highs = [t.zeros(1, 24, 7, 2, 2) for _ in self.windows]
        self.wave = t.arange(160000).float().expand(1, 2, -1)
        self.noise = SimpleNamespace(seed=42, generate_noise=Mock(
            return_value=t.arange(35).float().view(1, 1, -1, 1, 1).expand(1, 24, 35, 2, 2)))
        self.guider = SimpleNamespace(model_patcher=object(), sample=Mock())
        self.sampler = object()
        self.sigmas = t.tensor([.25, .125, 0.])

    def refine(self, **kwargs):
        vae = SimpleNamespace(encode=lambda pcm: pcm[:, ::800].movedim(1, 2).unsqueeze(1).expand(-1, 32, -1, -1))
        return pd.refine_windows(self.highs, self.windows, self.wave, vae,
                                 self.noise, self.guider, self.sampler, self.sigmas, **kwargs)

    def test_default_keeps_advanced_sampler_primary_output(self):
        self.legacy.execute.side_effect = [({"samples": AV([v + 1, None])}, None) for v in self.highs]
        result = self.refine()
        self.assertEqual(self.legacy.execute.call_count, 2)
        self.guider.sample.assert_not_called()
        self.assertTrue(all((v == 1).all() for v in result))

    def test_optimized_joint_sampling_no_x0_collector_or_audio_transfer(self):
        t = self.t
        self.utils.PROGRESS_BAR_ENABLED = False
        self.guider.sample.side_effect = lambda noise, *a, **kw: AV([noise.tensors[0], object()])
        result = self.refine(optimized=True)
        self.legacy.execute.assert_not_called()
        self.noise.generate_noise.assert_called_once()
        self.assertEqual(self.preview.call_args_list, [call(self.guider.model_patcher, 2)] * 2)
        self.assertEqual(self.guider.sample.call_count, 2)
        for i, invocation in enumerate(self.guider.sample.call_args_list):
            field, av, sampler, sigmas = invocation.args
            self.assertIs(sampler, self.sampler)
            self.assertIs(sigmas, self.sigmas)
            self.assertIs(av.tensors[0], self.highs[i])
            first_sample = round(self.windows[i][0] * 32000 / 24) % self.wave.shape[-1]
            self.assertEqual(av.tensors[1][0, 0, 0, 0].item(), first_sample)
            self.assertFalse(field.tensors[1].any())
            opts = invocation.kwargs
            self.assertEqual(opts["seed"], 42)
            self.assertTrue(opts["disable_pbar"])
            self.assertIs(opts["callback"], self.preview.return_value)
            video, audio = opts["denoise_mask"].tensors
            self.assertTrue(video.all())
            self.assertFalse(audio.any())
            expected = (t.arange(7) - (5 if i == 0 else 0)) % 35
            self.assertTrue(t.equal(result[i][0, 0, :, 0, 0], expected))

    def test_interruption_stops_before_next_window(self):
        self.interrupt.side_effect = [None, None, None, InterruptedError]
        self.guider.sample.return_value = AV([self.highs[0], None])
        with self.assertRaises(InterruptedError):
            self.refine(optimized=True)
        self.guider.sample.assert_called_once()
        self.assertFalse(self.guider.sample.call_args.kwargs["disable_pbar"])
        self.legacy.execute.assert_not_called()

    def test_bad_video_still_rejected_without_retry(self):
        self.guider.sample.return_value = AV([self.highs[0] + float("nan"), None])
        with self.assertRaisesRegex(ValueError, "invalid video"):
            self.refine(optimized=True)
        self.guider.sample.assert_called_once()
        self.legacy.execute.assert_not_called()
