"""FoxHunter 00/01: bounded, non-looping LBH 3D + frozen-audio H3 detail."""

# The H3 AV grid is 17k+5 frames <-> 5k+2 latent rows. Starting a new
# window every 3 blocks advances exactly 51 frames AND 85 audio tokens.
# Four blocks per window leave 22 frames / 7 rows of shared context.
_STRIDE = 15
_OVERLAP = 7


def _frames(rows):
    if rows < 2 or rows % 5 != 2:
        raise ValueError("FoxHunter HQ: expected an H3 5k+2-row video latent.")
    return rows // 5 * 17 + 5


def _windows(rows):
    _frames(rows)
    for start in range(0, rows, _STRIDE):
        stop = min(rows, start + _STRIDE + _OVERLAP)
        yield start, stop
        if stop == rows:
            break


def _place(target, start, chunk):
    """Blend estimates of the same latent rows only; no retiming or padding."""
    import torch

    dest = target[:, :, start:start + chunk.shape[2]]
    common = _OVERLAP if start else 0
    if common:
        weight = torch.linspace(0, 1, common, device=dest.device, dtype=dest.dtype)
        dest[:, :, :common].lerp_(chunk[:, :, :common], weight.view(1, 1, -1, 1, 1))
    dest[:, :, common:].copy_(chunk[:, :, common:])


def _upscale(video, width, height):
    import torch
    import comfy.model_management as mm
    from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel

    weights = LatentUpscaleModelLoader.execute(
        "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors")[0]
    rows = video.shape[2]
    high = video.new_empty((*video.shape[:3], height // 16, width // 16), device="cpu")
    # Finish all LBH work before sampling, so the DiT need not swap out
    # repeatedly. Keep a guard block on each available side of the 3D conv.
    for start, stop in _windows(rows):
        mm.throw_exception_if_processing_interrupted()
        lo, hi = max(0, start - 5), min(rows, stop + 5)
        part = MiniMaxH3LatentUpscaleWithModel.execute(
            weights, {"samples": video[:, :, lo:hi]}, width, height)[0]["samples"].cpu()
        if part.shape != high[:, :, lo:hi].shape or not torch.isfinite(part).all():
            raise ValueError("FoxHunter HQ: invalid H3 latent after LBH 3D.")
        _place(high, start, part[:, :, start - lo:stop - lo])
        del part
    return high


class _WindowNoise:
    def __init__(self, seed, values):
        self.seed, self.values = seed, values

    def generate_noise(self, latent):
        import torch
        av = latent["samples"]
        return type(av)([self.values, torch.zeros_like(av.tensors[1])])


def finish_linear(samples, width, height, vae, noise, guider, sampler, sigmas, *, source=None):
    """Refine using reference-only guidance. Never replay a keyframe on each window."""
    import torch
    import comfy.model_management as mm
    from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced
    from .handoff import FoxHunterRefineContext

    av = samples["samples"]
    video, audio = av.tensors
    if (video.ndim != 5 or video.shape[:2] != (1, 24)
            or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2) or not audio.shape[-1]):
        raise ValueError("FoxHunter HQ: connect one native H3 AV clip at 24 fps.")
    rows = video.shape[2]
    windows = list(_windows(rows))
    if min(width, height) < 32 or width % 32 or height % 32:
        raise ValueError("FoxHunter HQ: target dimensions must be multiples of 32.")
    if not (0 < sigmas[0] <= 0.5 and sigmas[-1] == 0 and (sigmas.diff() < 0).all()):
        raise ValueError("FoxHunter HQ: use a bounded low-sigma detail schedule.")

    high = _upscale(video, width, height)
    # Preserve the guided motion from pass 1. MASK_39 additionally pins the
    # original full-resolution prefix from the MP4 or matching Handoff.
    if source is not None and source.method == "MASK_39":
        _, pinned = FoxHunterRefineContext().refine_context(
            None, {"samples": type(av)([high, audio])}, vae, None, source)
        high = pinned["samples"].tensors[0]
        mask = pinned["noise_mask"].tensors[0]
    elif samples.get("noise_mask") is not None:
        mask = torch.nn.functional.interpolate(
            samples["noise_mask"].tensors[0][:, :1].to(high), size=high.shape[2:], mode="nearest")
    else:
        mask = torch.ones_like(high[:, :1])

    # A single seed field on the original timeline; overlap rows see the
    # same noise, video and audio in both windows. Audio is never resampled.
    field = noise.generate_noise({"samples": high}).cpu()
    result = torch.empty_like(high)
    print(f"[FoxHunter HQ] LBH 3D {width}x{height}, {len(windows)} linear windows, "
          f"{len(sigmas)-1} steps, original audio locked", flush=True)
    for start, stop in windows:
        mm.throw_exception_if_processing_interrupted()
        offset = start // _STRIDE * 85
        tokens = round(_frames(stop - start) * 40 / 24)
        track = audio[..., offset:offset + tokens].cpu().contiguous()
        # 00 can replace audio with a user clip of a different duration.
        # Pad the read-only context only, never alter the delivered track.
        if track.shape[-1] < tokens:
            track = torch.nn.functional.pad(track, (0, tokens - track.shape[-1]))
        base = high[:, :, start:stop]
        vm = mask[:, :, start:stop]
        latent = {"samples": type(av)([base.contiguous(), track]),
                  "noise_mask": type(av)([vm.contiguous(), torch.zeros_like(track[:, :1])])}
        local = _WindowNoise(noise.seed, field[:, :, start:stop].contiguous())
        out = SamplerCustomAdvanced.execute(local, guider, sampler, sigmas, latent)[0]
        refined = out["samples"].tensors[0].to(high)
        if refined.shape != base.shape or not torch.isfinite(refined).all():
            raise ValueError("FoxHunter HQ: invalid video after detail pass.")
        _place(result, start, torch.where(vm == 0, base, refined))
        del out, refined, latent
    finished = dict(samples, samples=type(av)([result, audio]))
    finished.pop("noise_mask", None)
    return finished


def decode_linear(samples, vae):
    """Stream at most 73 frames per VAE call. Keep the real first/last frames."""
    import comfy.model_management as mm

    video = samples["samples"].tensors[0]
    rows = video.shape[2]
    frames = _frames(rows)
    output = None
    # Each 22-frame overlap gives both neighbours 11 frames of decoder
    # context. H3 uses 5 frames of overlap internally on this same grid.
    guard = _frames(_OVERLAP) // 2
    for start, stop in _windows(rows):
        mm.throw_exception_if_processing_interrupted()
        part = vae.decode(video[:, :, start:stop].contiguous())
        if part.ndim == 5 and part.shape[0] == 1:
            part = part[0]
        if part.shape != (_frames(stop - start), video.shape[-2] * 16, video.shape[-1] * 16, 3):
            raise ValueError("FoxHunter HQ: VAE decode changed the H3 timeline or resolution.")
        if output is None:
            output = part.new_empty((frames, *part.shape[1:]), device="cpu")
        left = guard if start else 0
        right = len(part) - (guard if stop < rows else 0)
        offset = start // 5 * 17
        output[offset + left:offset + right].copy_(part[left:right])
        del part
    return output
