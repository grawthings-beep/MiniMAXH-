"""FoxHunter 04: process an already closed 24 fps AV cycle, never its endpoints alone."""
from time import perf_counter

from .perfect_speed import window_plan
from .perfect_vae import encode_ring


def _upscale_loop(images, vae, upscale, refine=None, compact=False, optimized=False):
    """Overlapping native H3 windows. Keep the playback seam inside a window.

    A source period need not divide 17 (e.g. 120 frames). Never change that
    period to satisfy the codec. Pad *each window* from the ring to 17k+5,
    drop the VAE guards and blend only reconstructions of the very same frame.
    """
    import torch

    n, h, w, _ = images.shape
    if h % 16 or w % 16:
        raise ValueError("FoxHunter 04: H3 video dimensions must be multiples of 16.")
    block = 17
    overlap = block
    fade = torch.arange(1, overlap + 1, dtype=torch.float32) / (overlap + 1)
    # Stage the small latents on CPU. Swapping VAEs / LBH / the diffusion
    # model in and out for every window costs more than the entire decode.
    windows = window_plan(n, compact)
    started = perf_counter()
    encoded = encode_ring(images, vae, windows) if optimized else None
    shared = encoded is not None
    if not shared:
        encoded = []
        for origin, length, _ in windows:
            idx = torch.arange(origin, origin + length) % n
            encoded.append(vae.encode(images.index_select(0, idx)).cpu())
    print(f"[foxhunter 04] VAE encode: {len(windows)} windows, shared={shared}, "
          f"{perf_counter()-started:.1f}s", flush=True)
    started = perf_counter()
    highs = []
    for video in encoded:
        high = upscale(video, w * 2, h * 2).cpu()
        if not torch.isfinite(high).all():
            raise ValueError("FoxHunter 04: non-finite LBH 3D latent.")
        highs.append(high)
    del encoded
    print(f"[foxhunter 04] LBH x2: {perf_counter()-started:.1f}s", flush=True)
    if refine is not None:
        # Both 17-frame guards are for VAE context. In compact mode exclude
        # them from the expensive DiT, not from the VAE. Keep the complete
        # 17-frame blend and 5-frame H3 tail in the sampled interior.
        guard = block if compact else 0
        slices = [(origin + guard, length - 2 * guard) for origin, length, _ in windows]
        centers = [v[:, :, 5:-5].contiguous() for v in highs] if compact else highs
        restored = refine(centers, slices)
        if len(restored) != len(windows):
            raise ValueError("FoxHunter 04: missing a detail window.")
        if compact:
            highs = [torch.cat((v[:, :, :5], mid, v[:, :, -5:]), dim=2)
                     for v, mid in zip(highs, restored)]
        else:
            highs = restored
        del centers, restored
    started = perf_counter()
    result = torch.zeros((n, h * 2, w * 2, 3), dtype=torch.float32, device="cpu")
    for high, (origin, length, kept) in zip(highs, windows):
        start = origin + block
        # Only after full LBH and detail. Stock decode_temporal consumes
        # seven tokens per chunk, advancing by five. Drop the final chunk;
        # all preceding inputs (including two-token lookahead) are intact.
        if shared and high.shape == (1, 24, (length - 5) // 17 * 5 + 2, h // 8, w // 8):
            high = high[:, :, :-5].contiguous()
            length -= block
        decoded = vae.decode(high)
        if decoded.ndim == 5 and decoded.shape[0] == 1:
            decoded = decoded[0]
        if decoded.shape != (length, h * 2, w * 2, 3):
            raise ValueError(f"FoxHunter 04: expected {length} x2 H3 frames, got {tuple(decoded.shape)}.")
        frames = decoded[block:block + kept].to(device="cpu", dtype=torch.float32)
        weights = torch.ones(kept)
        weights[:overlap], weights[-overlap:] = fade, 1 - fade
        # Split a wrap into contiguous runs instead of allocating another
        # high-resolution video for index_add or a post-process rotation.
        offset = 0
        while offset < kept:
            dst = (start + offset) % n
            size = min(kept - offset, n - dst)
            part = slice(offset, offset + size)
            result[dst:dst + size].addcmul_(frames[part], weights[part, None, None, None])
            offset += size
        del frames, decoded
    print(f"[foxhunter 04] VAE decode + blend: {perf_counter()-started:.1f}s", flush=True)
    return result.clamp_(0, 1)


def _lbh_x2(images, vae, refine=None, compact=False, optimized=False):
    import comfy.model_management as mm
    from comfy.utils import ProgressBar
    from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel

    weights = LatentUpscaleModelLoader.execute(
        "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors")[0]
    progress = ProgressBar(len(window_plan(len(images), compact)))

    def upscale(video, width, height):
        mm.throw_exception_if_processing_interrupted()
        high = MiniMaxH3LatentUpscaleWithModel.execute(
            weights, {"samples": video}, width, height)[0]["samples"]
        progress.update(1)
        return high

    return _upscale_loop(images, vae, upscale, refine, compact, optimized)


def _double_fps(images, interpolate):
    """Feed each batch one lookahead, including frame zero after the last."""
    import torch

    n = len(images)
    result = images.new_empty((2 * n, *images.shape[1:]), device="cpu")
    for start in range(0, n, 8):
        end = min(start + 8, n)
        part = images[start:end + 1] if end < n else torch.cat((images[start:], images[:1]))
        # VFI holds the terminal image twice. Both copies belong to the next
        # batch; keep only originals and interpolated midpoints before it.
        doubled = interpolate(part, source_fps=24.0, target_fps=48.0, scale=1.0, batch_size=1)
        if len(doubled) < 2 * (end - start):
            raise ValueError("FoxHunter 04: RIFE returned too few frames.")
        result[2 * start:2 * end].copy_(doubled[:2 * (end - start)])
        del part, doubled
    return result


def _rife_x2(images):
    from contextlib import nullcontext
    from pathlib import Path
    import torch
    import comfy.model_management as mm
    from comfy.utils import ProgressBar
    import folder_paths
    import nodes

    if not (Path(folder_paths.models_dir) / "rife" / "flownet.pkl").is_file():
        raise FileNotFoundError("FoxHunter 04: missing startup weight models/rife/flownet.pkl.")
    device = mm.get_torch_device()
    cuda = device.type == "cuda"
    if cuda:
        mm.free_memory(3 * 1024**3, device)
    # Use the pinned VFI cache and wrapper directly. Its public node's CPU
    # branch calls torch.nullcontext, which does not exist in PyTorch.
    vfi = nodes.NODE_CLASS_MAPPINGS["RIFEInterpolation"]()
    model = vfi._get_or_load_model("flownet.pkl", use_fp16=cuda)
    progress = ProgressBar(len(images))

    def interpolate(part, **kwargs):
        mm.throw_exception_if_processing_interrupted()
        with torch.amp.autocast("cuda") if cuda else nullcontext():
            result = model.interpolate_frames(part, **kwargs)
        progress.update(len(part) - 1)
        return result

    return _double_fps(images, interpolate)


def _preview(images):
    """Resize in short batches before duplicating, never double full-size VRAM."""
    import torch
    import torch.nn.functional as F

    n, h, w, _ = images.shape
    scale = min(1.0, 512 / max(h, w))
    size = tuple(max(2, 2 * round(dim * scale / 2)) for dim in (h, w))
    check = torch.empty((2 * n, *size, 3), dtype=torch.float32, device="cpu")
    for start in range(0, n, 8):
        batch = images[start:start + 8]
        if size != (h, w):
            batch = F.interpolate(batch.movedim(-1, 1), size=size, mode="bilinear",
                                  align_corners=False, antialias=True).movedim(1, -1)
        check[start:start + len(batch)].copy_(batch)
    check[n:].copy_(check[:n])
    return check


class FoxHunterPerfectFinish:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio", "fps", "check_images", "check_audio")
    FUNCTION = "finish"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "audio": ("AUDIO",), "vae": ("VAE",),
            "upscale": ("BOOLEAN", {"default": True, "tooltip": "LBH 3D ×2・循環処理。音声は再生成しません。"}),
            "rife": ("BOOLEAN", {"default": False, "tooltip": "最後→先頭も含めて24→48fpsに補間。"}),
        }, "optional": {
            "audio_vae": ("VAE",), "noise": ("NOISE",), "guider": ("GUIDER",),
            "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            # Old 04 graphs do not have a guider or schedule. Opt in only
            # in the new generated graph, not on loading an old saved graph.
            "refine": ("BOOLEAN", {"default": False, "tooltip": "拡大ON時、元絵を再参照し映像だけを低ノイズで再描画。"}),
            "compact": ("BOOLEAN", {"default": False, "tooltip": "VAEの前後余白を再描画せず拡大処理を効率化。"}),
            "optimized": ("BOOLEAN", {"default": False, "tooltip": "標準H3 VAE・17の倍数の尺で重複処理を省略。"}),
        }}

    def finish(self, images, audio, vae, upscale=True, rife=False, audio_vae=None,
               noise=None, guider=None, sampler=None, sigmas=None, refine=False, compact=False,
               optimized=False):
        import torch

        if images.ndim != 4 or images.shape[-1] != 3 or len(images) < 17:
            raise ValueError("FoxHunter 04: expected one complete RGB loop at 24 fps.")
        rate = int(audio["sample_rate"])
        wave = audio["waveform"].detach().cpu()
        samples = round(rate * len(images) / 24)
        if (rate <= 0 or wave.ndim != 3 or wave.shape[0] != 1 or not wave.is_floating_point()
                or abs(wave.shape[-1] - samples) > 1 or not torch.isfinite(wave).all()):
            raise ValueError("FoxHunter 04: audio must cover exactly one 24 fps cycle.")
        # Only a possible sub-sample rounding discrepancy. Preserve the
        # already-closed waveform; do not fade or re-synthesize it here.
        if wave.shape[-1] < samples:
            wave = torch.cat((wave, wave[..., :1]), dim=-1)
        wave = wave[..., :samples]
        images = images.detach().to(device="cpu", dtype=torch.float32)
        started = perf_counter()
        options = {"compact": compact}
        if optimized:
            options["optimized"] = True
        if upscale and refine:
            from functools import partial
            from .perfect_detail import refine_windows

            if rate != 32000 or wave.shape[1] != 2 or any(
                    value is None for value in (audio_vae, noise, guider, sampler, sigmas)):
                raise ValueError("04: refine requires the new 04 graph and native 32 kHz stereo audio.")
            detail = partial(refine_windows, wave=wave, audio_vae=audio_vae,
                             noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, optimized=optimized)
            images = _lbh_x2(images, vae, detail, **options)
        elif upscale:
            images = _lbh_x2(images, vae, **options)
        print(f"[foxhunter 04] {len(images)} frames, upscale={upscale}, "
              f"refine={upscale and refine}, compact={compact}, "
              f"finish before RIFE: {perf_counter()-started:.1f}s", flush=True)
        if rife:
            images = _rife_x2(images)
        return (images, dict(audio, waveform=wave), 48.0 if rife else 24.0,
                _preview(images), dict(audio, waveform=torch.cat((wave, wave), dim=-1)))
