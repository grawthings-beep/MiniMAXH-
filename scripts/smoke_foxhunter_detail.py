"""04 CPU smoke: run the real H3 joint sampler with a weightless DiT."""
from pathlib import Path
import sys


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
    from foxhunter_compat.perfect_detail import refine_windows
    from foxhunter_compat.perfect_speed import FoxHunterLoopPreset
    from foxhunter_compat.perfect_finish import _upscale_loop
    from foxhunter_compat.refine import FoxHunterRefineSigmas
    sys.path.insert(0, str(root))
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # initialize ComfyUI before its extras
    import torch
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy_extras.nodes_custom_sampler import BasicGuider, KSamplerSelect, RandomNoise

    torch.set_num_threads(1)
    torch.manual_seed(42)
    cpu = torch.device("cpu")
    audio_inputs, observed = [], []

    class AudioEncoder:
        def encode(self, pcm):
            assert pcm.shape in ((1, 178 * 800, 2), (1, 150 * 800, 2))
            tokens = pcm[:, ::800].movedim(-1, 1).unsqueeze(1).expand(-1, 32, -1, -1).contiguous()
            audio_inputs.append(tokens.clone())
            return tokens

    class EmptyDiT(MiniMaxH3Model):
        # Keep H3 forward's real audio schedule / masking, replace its network.
        def __init__(self, dtype, **kwargs):
            torch.nn.Module.__init__(self)
            self.dtype = dtype
            self.patch_size = (1, 2, 2)
            self.sigma_shift_video, self.sigma_shift_audio = 12.0, 3.0
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def preprocess_text_embeds(self, text):
            return text

        def _forward(self, streams, timestep, context, options, minimax_payload,
                     denoise_mask, audio_denoise_mask, **kwargs):
            assert denoise_mask is None  # all video pixels are refinable
            assert audio_denoise_mask is not None and not audio_denoise_mask.any()
            assert len(minimax_payload["refs"]) == 1
            observed.append(streams[1].clone())
            return [torch.zeros_like(streams[0]), torch.ones_like(streams[1])]

    config = comfy.supported_models.MiniMaxH3({"dtype": torch.float32})
    model = comfy.model_base.MiniMaxH3(config, device=cpu, unet_model=EmptyDiT)
    patcher = comfy.model_patcher.ModelPatcher(model, cpu, cpu)
    reference = {"kind": "image", "latent_h": 4, "latent_w": 6, "latent": torch.rand(1, 24, 1, 4, 6)}
    cond = [[torch.rand(1, 4, 8), {"minimax_refs": [reference]}]]
    guider = BasicGuider.execute(patcher, cond)[0]
    noise = RandomNoise.execute(42)[0]
    sampler = KSamplerSelect.execute("euler")[0]
    sigmas, = FoxHunterRefineSigmas().schedule(patcher, 4, 0.25)
    wave = torch.rand(1, 2, 136000)
    original = wave.clone()
    highs = [torch.ones(1, 24, 32, 4, 6) for _ in range(2)]
    windows = [(-51, 107), (0, 107)]
    with torch.inference_mode():
        outputs = refine_windows(highs, windows, wave, AudioEncoder(), noise, guider, sampler, sigmas)
    assert len(outputs) == 2 and len(observed) == 8
    assert torch.equal(wave, original)
    assert not torch.equal(audio_inputs[0], audio_inputs[1])
    for step, track in enumerate(observed):
        torch.testing.assert_close(track, audio_inputs[step // 4])
    for video, high in zip(outputs, highs):
        assert video.device == cpu and video.shape == high.shape
        assert torch.isfinite(video).all() and not torch.equal(video, high)
    # The first window starts 15 latent rows before the second. Same input
    # and per-position noise should produce identical overlapping rows.
    torch.testing.assert_close(outputs[0][:, :, 15:], outputs[1][:, :, :17])
    print("[foxhunter] 04 detail CPU: 2 joint windows × 4 Euler steps, frozen audio and shared noise OK")

    audio_inputs.clear()
    observed.clear()
    with torch.inference_mode():
        optimized = refine_windows(highs, windows, wave, AudioEncoder(), noise, guider, sampler,
                                   sigmas, optimized=True)
    assert len(observed) == 8 and torch.equal(wave, original)
    assert all(torch.equal(a, b) for a, b in zip(outputs, optimized))
    print("[foxhunter] 04 detail CPU: video-only sampler output matches full sampler OK")

    class GuardCodec:
        def encode(self, frames):
            assert frames.shape == (124, 32, 48, 3)
            return torch.ones(1, 24, 37, 2, 3)

        def decode(self, latent):
            assert latent.shape == (1, 24, 37, 4, 6)
            assert (latent[:, :, :5] == 1).all() and (latent[:, :, -5:] == 1).all()
            assert not (latent[:, :, 5:-5] == 1).all()
            return torch.ones(124, 64, 96, 3)

    audio_inputs.clear()
    observed.clear()
    sigmas, refine, compact, _ = FoxHunterLoopPreset().choose(FoxHunterLoopPreset.STANDARD)
    assert refine and compact
    wave = torch.rand(1, 2, 272000)
    original = wave.clone()

    def sample(highs, windows):
        assert windows == [(-34, 90), (34, 90), (102, 90)]
        return refine_windows(highs, windows, wave, AudioEncoder(), noise, guider, sampler, sigmas)

    with torch.inference_mode():
        output = _upscale_loop(torch.zeros(204, 32, 48, 3), GuardCodec(),
                               lambda x, w, h: x.repeat_interleave(2, -1).repeat_interleave(2, -2),
                               sample, compact=True)
    assert len(observed) == 6 and output.shape == (204, 64, 96, 3)
    assert torch.equal(wave, original)
    for step, track in enumerate(observed):
        torch.testing.assert_close(track, audio_inputs[step // 2])
    print("[foxhunter] 04 Standard CPU: 3 × 90 frames × 2 steps, 204 frames, VAE guards and audio OK")


if __name__ == "__main__":
    main()
