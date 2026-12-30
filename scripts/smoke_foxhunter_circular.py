"""Exercise 04B's pinned Comfy wrappers and AV decode on CPU without weights."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    # Run from the ComfyUI root, or pass the two source trees for local checks.
    root = Path.cwd()
    core, plugin = sys.argv[1:] or (root, root / "custom_nodes/ComfyUI-MiniMaxH3-Loop")
    sys.path.insert(0, str(core))
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # initialize ComfyUI before its extras
    import torch
    import comfy.model_patcher
    import comfy.utils
    from comfy.patcher_extension import WrappersMP
    from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV

    spec = importlib.util.spec_from_file_location("h3loop", Path(plugin) / "__init__.py")
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)
    patch = loop.NODE_CLASS_MAPPINGS["MiniMaxH3Loop"]()
    decode = loop.NODE_CLASS_MAPPINGS["MiniMaxH3LoopDecode"]()
    torch.set_num_threads(1)
    torch.manual_seed(11)
    cpu = torch.device("cpu")
    base = comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), cpu, cpu)

    # Synthetic VAEs preserve H3's temporal grids: 5 video latents per 17
    # frames plus a two-latent tail, and 40 audio latents per second.
    vae = SimpleNamespace(decode=lambda z: torch.zeros(1, (z.shape[2] - 2) // 5 * 17 + 5, 64, 96, 3))
    audio_vae = SimpleNamespace(audio_sample_rate=32000, decode=lambda z: torch.zeros(1, z.shape[-1] * 800, 2))
    for views in (1, 2):
        model, = patch.patch(base, pad_clips=1, views=views, rotate=True)
        sample, = model.get_all_wrappers(WrappersMP.SAMPLER_SAMPLE)
        forward, = model.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)
        for length in (107, 158, 209, 260, 311, 362):
            latent = EmptyMiniMaxH3LatentAV.execute(96, 64, length)[0]
            video, audio = (torch.randn_like(x) for x in latent["samples"].unbind())
            noise, shapes = comfy.utils.pack_latents([video, audio])
            guider = SimpleNamespace(inner_model=SimpleNamespace(latent_shapes=shapes))
            sigmas = torch.tensor([1., .5, 0.])
            opts = {"seed": 11, "model_options": comfy.model_patcher.create_model_options_clone(model.model_options)}
            sample(lambda *args: None, guider, sigmas, opts, None, noise)
            transformer = opts["model_options"]["transformer_options"]
            transformer["sigmas"] = sigmas[1:2]
            calls = []

            def identity(streams, timestep, context, options, **kwargs):
                calls.append(streams[0].shape[2])
                return streams

            v, a = forward(identity, [video, audio], sigmas[1], None, transformer)
            assert calls == [video.shape[2] + 10] * views, calls
            assert v.shape == video.shape and a.shape == audio.shape
            assert torch.equal(v[:, :, :-2], video[:, :, :-2])
            assert torch.equal(v[:, :, :2], v[:, :, -2:])
            assert torch.allclose(a[..., :-8], audio[..., :-8])
            assert torch.equal(a[..., :8], a[..., -8:])
            images, track = decode.decode(latent, vae, audio_vae, pad_clips=1)
            samples = track["waveform"].shape[-1]
            assert len(images) == length - 5 and samples * 24 == track["sample_rate"] * len(images)
            print(f"[foxhunter] CPU circular views={views} length={length}: {len(images)} frames, {samples} samples")


if __name__ == "__main__":
    main()
