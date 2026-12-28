"""FoxHunter 04A: close an in-motion I2VA excerpt using H3's joint AV mask."""

from .handoff import A, FRAMES, V

FPS = 24


def core_size(length):
    if not 107 <= length <= 362 or length % 17 != 5:
        raise ValueError("04A: bridge length must be 17k+5 frames (107..362).")
    # Match circular loops of 102/153/204 frames on the exact AV grid.
    # Off-grid take: a 40th frame makes a 158-frame bridge exactly 5 s.
    return FRAMES if (length - FRAMES) % 51 == 0 else FRAMES + 1


def _wave(audio):
    samples = audio["waveform"].detach().cpu()
    if (samples.ndim != 3 or samples.shape[:2] != (1, 2)
            or not samples.is_floating_point() or audio["sample_rate"] != 32000):
        raise ValueError("04A requires one decoded H3 stereo track at 32000 Hz.")
    return samples


def _proxy(images):
    # Bound analysis memory regardless of resolution. Do not allocate a second
    # full decoded anchor or a full-resolution difference batch on the GPU.
    h, w = images.shape[1:3]
    return images.detach()[:, ::max(1, h // 80), ::max(1, w // 80), :3].cpu().float()


def moving_start(images, size):
    """Prefer a sustained action with motion at both cuts, not a single flash."""
    if images.ndim != 4 or images.shape[-1] < 3 or len(images) < 56:
        raise ValueError("04A: connect at least 56 decoded 24 fps I2VA frames.")
    # Ignore the initial eight frames even if they have large VAE transients.
    skip = 8
    change = _proxy(images[skip:]).diff(dim=0).abs().mean(dim=(1, 2, 3))
    cap = change.quantile(.8).clamp_min(1 / 255)
    windows = change.clamp_max(cap).unfold(0, size - 1, 1)
    score = windows.mean(1) + windows[:, :4].mean(1).minimum(windows[:, -4:].mean(1))
    if score.max().item() < .001:
        print("[foxhunter 04A] Low-motion anchor; try a more active prompt or a different seed.", flush=True)
    # Break near-ties in favour of the earlier cut (less identity drift).
    return skip + int((score >= .99 * score.max()).nonzero()[0, 0])


def _pin(latent, core, track, vae, audio_vae):
    """Write into a freshly allocated native H3 latent, never a sampler output."""
    import torch
    from comfy_extras.nodes_minimax_h3 import _encode_ref_audio

    joint = latent["samples"]
    video, sound = joint.tensors
    vm, am = torch.ones_like(video[:, :1]), torch.ones_like(sound[:, :1])
    n = FRAMES * track["sample_rate"] // FPS  # 52000 samples = 65 audio tokens
    # Do all video VAE work before audio VAE work to avoid repeated swaps.
    same = len(core) == FRAMES
    video_tail = vae.encode(core[-FRAMES:])
    video_head = video_tail if same else vae.encode(core[:FRAMES])
    if video_tail.shape != video[:, :, :V].shape or video_head.shape != video_tail.shape:
        raise ValueError("04A: video VAE must encode 39 frames to 12 H3 video tokens.")
    video[:, :, :V].copy_(video_tail)
    video[:, :, -V:].copy_(video_head)
    vm[:, :, :V] = vm[:, :, -V:] = 0

    def encode(waveform):
        return _encode_ref_audio(audio_vae, {**track, "waveform": waveform})[0]

    audio_tail = encode(track["waveform"][..., -n:])
    audio_head = audio_tail if same else encode(track["waveform"][..., :n])
    if audio_tail.shape != sound[..., :A].shape or audio_head.shape != audio_tail.shape:
        raise ValueError("04A: expected exactly 65 H3 audio tokens per endpoint.")
    sound[..., :A].copy_(audio_tail)
    sound[..., -A:].copy_(audio_head)
    am[..., :A] = am[..., -A:] = 0
    return {**latent, "noise_mask": type(joint)([vm, am])}


class FoxHunterAVBridge:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("LATENT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("bridge", "core_images", "core_audio")
    FUNCTION = "prepare"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "audio": ("AUDIO",), "vae": ("VAE",), "audio_vae": ("VAE",),
            "length": ("INT", {"default": 192, "min": 107, "max": 362, "step": 17,
                              "tooltip": "Bridge frames → output: 141→102, 158→120, 192→153, 243→204."}),
        }}

    def prepare(self, images, audio, vae, audio_vae, length=192):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        size = core_size(length)
        start = moving_start(images, size)
        h, w = images.shape[1:3]
        if h % 32 or w % 32:
            raise ValueError("04A: use native H3 frames (width and height multiples of 32).")
        core = images[start:start + size, ..., :3].detach().cpu().clone()
        wave = _wave(audio)
        offset = round(start * audio["sample_rate"] / FPS)
        count = round(size * audio["sample_rate"] / FPS)
        # Audio ends on the nearest 40 Hz token. If this excerpt ends on
        # the last frame, it may need up to half a token of earlier samples.
        if offset + count > wave.shape[-1] + 400:
            raise ValueError("04A: I2VA audio is too short for the selected video window.")
        offset = min(offset, wave.shape[-1] - count)
        track = {**audio, "waveform": wave[..., offset:offset + count].clone()}
        latent, _ = _empty_av_latent(w, h, length)
        print(f"[foxhunter 04A] core [{start}:{start + size}], bridge {length} → "
              f"{length - 2 * FRAMES + size} frames at 24 fps", flush=True)
        return _pin(latent, core, track, vae, audio_vae), core, track


def _splice_audio(audio, core_audio, size, frames):
    import torch

    wave, core = _wave(audio), _wave(core_audio).clone()
    rate = audio["sample_rate"]
    start = FRAMES * rate // FPS
    stop = start + round(frames * rate / FPS) - core.shape[-1]
    width = round(rate * .005)
    expected = round((frames - size + 2 * FRAMES) * rate / FPS)
    if core.shape[-1] != round(size * rate / FPS) or abs(wave.shape[-1] - expected) > 400:
        raise ValueError("04A: expected the complete decoded bridge audio and its matching core audio.")
    # Blend only within the matching 39-frame handles. No time is removed,
    # so the clip remains sample-aligned even at fractional durations.
    fade = .5 - .5 * torch.linspace(0, torch.pi, width, dtype=core.dtype).cos()
    core[..., :width].copy_(torch.lerp(wave[..., stop:stop + width].to(core), core[..., :width], fade))
    core[..., -width:].lerp_(wave[..., start - width:start].to(core), fade)
    return {**audio, "waveform": torch.cat((core, wave[..., start:stop]), dim=-1)}


def _join_ratio(left, right):
    # Diagnostic only: compare the step across a seam to its immediate neighbours.
    a, b = _proxy(left[-3:]), _proxy(right[:3])
    normal = (a.diff(dim=0).abs().mean() + b.diff(dim=0).abs().mean()) * .5
    return float((b[0] - a[-1]).abs().mean() / normal.clamp_min(.001))


class FoxHunterBridgeFinish:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("IMAGE", "AUDIO")
    FUNCTION = "finish"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "audio": ("AUDIO",),
                             "core_images": ("IMAGE",), "core_audio": ("AUDIO",)}}

    def finish(self, images, audio, core_images, core_audio):
        import torch

        size = core_size(len(images))
        if len(core_images) != size or images.shape[1:] != core_images.shape[1:]:
            raise ValueError("04A: join the decoded bridge and its matching core before upscaling.")
        middle = images[FRAMES:-FRAMES]
        print(f"[foxhunter 04A] seam step / nearby motion: "
              f"out={_join_ratio(core_images, middle):.2f}, wrap={_join_ratio(middle, core_images):.2f}", flush=True)
        track = _splice_audio(audio, core_audio, size, size + len(middle))
        return torch.cat((core_images.cpu(), middle.cpu()), dim=0), track
