"""04 C: exercise the private Circular Time module and a tiny H3 on CPU."""
import asyncio
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def main():
    # Docker runs in ComfyUI. Local checks can pass the three source checkouts.
    args = [Path(path).resolve() for path in sys.argv[1:]]
    core = args[0] if args else Path.cwd()
    refmod = args[2] if len(args) > 2 else core / "custom_nodes/ComfyUI-MiniMaxH3Mod"
    if len(args) > 1:
        package = ModuleType("foxhunter_time")
        package.__path__ = [str(args[1])]
        sys.modules["foxhunter_time"] = package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
    from foxhunter_compat.perfect_reference import FoxHunterPerfectReference
    from foxhunter_compat.perfect_time import FoxHunterTimeEncoder, FoxHunterTimeDecode
    sys.path.insert(0, str(core))
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import torch
    import comfy.model_patcher
    import comfy.nested_tensor
    import comfy.samplers
    import comfy.supported_models
    from comfy.patcher_extension import WrappersMP
    from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(11)
    assert asyncio.run(nodes.load_custom_node(str(refmod)))
    refs = [{"kind": "image", "latent_h": 8, "latent_w": 4, "latent": torch.rand(1, 24, 1, 8, 4)}]
    native = [[torch.rand(1, 8, 64), {"minimax_refs": refs}]]
    positive, = FoxHunterPerfectReference().apply(native, True, 1.0)
    assert positive[0][1]["minimax_refs"][1]["refmod"]

    # Use a real one-block H3 with synthetic weights. The sampler has to call
    # the patched rotary table in its own layout, including both stills.
    config = comfy.supported_models.MiniMaxH3(dict(
        image_model="minimax_h3", hidden_size=128, num_layers=1, token_refiner_num_layers=1,
        num_attention_heads=1, attention_head_dim=128, ffn_hidden_size=192, text_dim=64,
        time_embed_hidden_size=64, time_embed_dim=48))
    config.set_inference_dtype(torch.float32, None)
    base = config.get_model({}, device="cpu")
    dit = base.diffusion_model
    for name, p in dit.named_parameters():
        if "norm" in name and p.ndim == 1:
            p.fill_(1.)
        else:
            p.normal_(0., 0.05)
    dit.rope.inv_freq.copy_(10000. ** (-torch.arange(16) / 16))
    cpu = torch.device("cpu")
    original = comfy.model_patcher.ModelPatcher(base, cpu, cpu)
    original_rope = dit.rope_freqs
    encoder, decoder = FoxHunterTimeEncoder(), FoxHunterTimeDecode()

    def sample(model, latent, noise):
        guider = comfy.samplers.CFGGuider(model)
        guider.inner_set_conds({"positive": positive})
        guider.set_cfg(1.)
        return guider.sample(noise, latent["samples"], comfy.samplers.sampler_object("euler"),
                             torch.tensor([1., .5, 0.]), seed=11, disable_pbar=True)

    # Stand-in VAEs preserve H3's 17-frame video and 40 Hz audio grids.
    vae = SimpleNamespace(first_stage_model=SimpleNamespace(noncausal=False),
                          decode=lambda z: torch.zeros(1, (z.shape[2] - 2) // 5 * 17 + 5, 64, 96, 3))
    audio_vae = SimpleNamespace(audio_sample_rate=32000, decode=lambda z: torch.zeros(1, z.shape[-1] * 800, 2))
    for length in (107, 158, 209, 260, 311, 362):
        av = EmptyMiniMaxH3LatentAV.execute(96, 64, length)[0]
        model, latent = encoder.apply(original, av)
        video, audio = latent["samples"].unbind()
        frames = length - 5
        assert video.shape == (1, 24, frames // 17 * 5, 4, 6)
        assert audio.shape == (1, 32, 2, frames * 40 // 24)
        assert av["samples"].unbind()[0].shape[2] == video.shape[2] + 2
        if length == 158:
            noise = comfy.nested_tensor.NestedTensor([torch.randn_like(z) for z in (video, audio)])
            before = sample(original, latent, noise)
            sampled = sample(model, latent, noise)
            after = sample(original, latent, noise)
            assert all(torch.equal(x, y) for x, y in zip(before.unbind(), after.unbind()))
            assert torch.isfinite(sampled.unbind()[0]).all()
            assert not torch.equal(before.unbind()[0], sampled.unbind()[0])
            assert dit.rope_freqs == original_rope
            assert not original.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)
            latent = {"samples": sampled}
        images, sound = decoder.decode(latent, vae, audio_vae)
        assert images.shape == (frames, 64, 96, 3)
        assert sound["waveform"].shape == (1, 2, frames * sound["sample_rate"] // 24)
    try:
        encoder.apply(original, dict(av, noise_mask=torch.ones(1)))
    except ValueError as exc:
        assert "masked latent" in str(exc)
    else:
        raise AssertionError("Circular Time accepted a masked bridge")
    print("[foxhunter] 04 C CPU: RefMod, private RoPE patch, restoration and six AV periods OK")


if __name__ == "__main__":
    main()
