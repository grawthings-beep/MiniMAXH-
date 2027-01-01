"""FoxHunter 04: low-sigma, picture-conditioned detail on a closed video ring."""
from time import perf_counter


def _audio_window(wave, start, length):
    """Give H3 matching 40 Hz context (800 PCM samples/token), even across zero."""
    import torch

    offset = round(start * 32000 / 24)
    tokens = round(length * 40 / 24)
    idx = (torch.arange(tokens * 800, device="cpu") + offset) % wave.shape[-1]
    return wave.index_select(-1, idx).movedim(1, -1), tokens


class _WindowNoise:
    """Adjacent windows see the same noise at the same point of the motion."""

    def __init__(self, seed, ring, start):
        self.seed = seed
        self.ring = ring
        self.offset = round(start * 5 / 17)

    def generate_noise(self, latent):
        import torch
        from comfy.nested_tensor import NestedTensor

        video, audio = latent["samples"].tensors
        indices = (torch.arange(video.shape[2], device="cpu") + self.offset) % self.ring.shape[2]
        return NestedTensor([self.ring.index_select(2, indices), torch.zeros_like(audio)])


def _sample_video(noise, guider, sampler, sigmas, latent, optimized):
    if not optimized:
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced

        result = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
        return result["samples"].tensors[0].cpu()

    import latent_preview
    from comfy.utils import PROGRESS_BAR_ENABLED

    # SamplerCustomAdvanced's first output for H3. Comfy leaves nested inputs
    # untouched and the guider already unpacks the processed AV output. Keep
    # previews, but omit the x0 collector and transfer only the needed video.
    callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1)
    samples = guider.sample(noise.generate_noise(latent), latent["samples"], sampler, sigmas,
                            denoise_mask=latent["noise_mask"], callback=callback,
                            disable_pbar=not PROGRESS_BAR_ENABLED, seed=noise.seed)
    return samples.tensors[0].cpu()


def refine_windows(highs, windows, wave, audio_vae, noise, guider, sampler, sigmas, *, optimized=False):
    """Run one window at a time. Never pass the bridge's still-frame anchors.

    Encode all audio contexts first so we do not alternate between loading
    the diffusion model and the audio VAE for every chunk. The final mux uses
    the original waveform; the joint audio latent is read-only conditioning.
    """
    import torch
    import comfy.model_management as mm
    from comfy.nested_tensor import NestedTensor

    if wave.shape[:2] != (1, 2) or not highs or len(windows) != len(highs):
        raise ValueError("04: expected one stereo audio cycle and matching LBH windows.")
    if not (0 < sigmas[0] <= 0.5 and sigmas[-1] == 0 and (sigmas.diff() < 0).all()):
        raise ValueError("04: use the bounded FoxHunterRefineSigmas schedule.")
    begin = perf_counter()
    contexts = []
    for start, length in windows:
        mm.throw_exception_if_processing_interrupted()
        pcm, tokens = _audio_window(wave, start, length)
        track = audio_vae.encode(pcm).cpu()
        if track.shape != (1, 32, 2, tokens):
            raise ValueError(f"04: expected {tokens} H3 audio tokens, got {tuple(track.shape)}.")
        contexts.append(track)
    audio_done = perf_counter()

    # Five latent rows per 17 frames. In the 120-frame A variant only the
    # NOISE period is rounded; never stretch, trim or retime the actual clip.
    rows = round(wave.shape[-1] * 24 / 32000 * 5 / 17)
    shape = (*highs[0].shape[:2], rows, *highs[0].shape[-2:])
    ring = noise.generate_noise({"samples": highs[0].new_empty(shape)}).cpu()
    outputs = []
    print(f"[foxhunter 04] refine: {len(windows)} windows, {[length for _, length in windows]} frames, "
          f"{len(sigmas)-1} steps each, audio frozen, optimized={optimized}, "
          f"audio prep={audio_done-begin:.3f}s, noise={perf_counter()-audio_done:.3f}s", flush=True)
    for video, track, (start, length) in zip(highs, contexts, windows):
        started = perf_counter()
        mm.throw_exception_if_processing_interrupted()
        if video.shape[2] != (length - 5) // 17 * 5 + 2:
            raise ValueError("04: LBH video window does not match the H3 temporal grid.")
        # LBH removes the original masks. Build a fresh joint mask AFTER it.
        latent = {"samples": NestedTensor([video, track]),
                  "noise_mask": NestedTensor([torch.ones_like(video[:, :1]), torch.zeros_like(track[:, :1])])}
        local_noise = _WindowNoise(noise.seed, ring, start)
        refined = _sample_video(local_noise, guider, sampler, sigmas, latent, optimized)
        if refined.shape != video.shape or not torch.isfinite(refined).all():
            raise ValueError("04: invalid video after H3 detail pass. Disable refine to compare.")
        outputs.append(refined)
        print(f"[foxhunter 04] refined window {len(outputs)}/{len(windows)}: "
              f"{perf_counter()-started:.3f}s ({length} frames)", flush=True)
    print(f"[foxhunter 04] refine total: {perf_counter()-begin:.3f}s", flush=True)
    return outputs
