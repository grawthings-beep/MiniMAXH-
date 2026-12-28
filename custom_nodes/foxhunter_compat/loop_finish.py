"""Finish a first=last H3 generation on its actual output clock."""
import math


def cycle_frames(count, fps):
    if count < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("FoxHunter loop needs at least two frames and a positive FPS.")
    # H3 supplies N frames at 24 fps. FoxHunter's RIFE emits int(N/24*fps)
    # frames, holding the terminal image for every tick at or past (N-1)/24.
    # At 48 fps both copies must go; at 60 the last interval may be fractional.
    source = math.ceil(count * 24 / fps - 1e-8)
    if source >= 2 and int(source / 24 * fps) == count:
        return min(count, math.ceil((source - 1) * fps / 24))
    # An interpolator that already stops at the endpoint has just one copy.
    return count - 1


def cycle_audio(audio, frames, fps):
    import torch

    rate = int(audio["sample_rate"])
    samples = audio["waveform"].detach().cpu()
    if rate <= 0 or samples.ndim != 3 or not samples.is_floating_point():
        raise ValueError("FoxHunter loop expects floating-point audio [batch, channels, samples].")
    target = round(frames * rate / fps)
    available = samples.shape[-1]
    if available < 2 or target < 2 or target - available > min(available // 2, round(rate * .1)):
        raise ValueError("FoxHunter loop: audio too short. Use the generated track or match the clip duration.")

    # The discarded endpoint normally leaves ~1 frame of generated sound.
    # It is the next take of time zero. Fade it into the start of the loop
    # without sliding the track, touching the middle or shortening the period.
    width = min(available - target, round(rate * .030), target // 2)
    if width >= max(2, round(rate * .002)):
        body = samples[..., :target].clone()
        continuation = samples[..., target:target + width]
    else:
        # With no usable overlap, reflect a small decoder rounding shortfall
        # instead of padding with silence. Bridge only a few ms across the wrap.
        missing = max(0, target - available)
        if missing:
            body = torch.cat((samples, samples[..., -missing:].flip(-1)), dim=-1)
        else:
            body = samples[..., :target].clone()
        width = min(max(2, round(rate * .004)), target // 2)
        continuation = body[..., -width:].flip(-1)

    phase = torch.linspace(0, math.pi, width, device="cpu")
    weight = (.5 - .5 * phase.cos()).to(samples.dtype)
    body[..., :width] = torch.lerp(continuation, body[..., :width], weight)
    return {**audio, "waveform": body}


class FoxHunterLoopFinish:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("IMAGE", "AUDIO")
    FUNCTION = "finish"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "fps": ("FLOAT", {"forceInput": True}),
            "enabled": ("BOOLEAN", {"forceInput": True, "default": False}),
        }, "optional": {"audio": ("AUDIO",)}}

    def finish(self, images, audio=None, fps=24.0, enabled=False):
        # The inactive final branch still sees a two-frame, silent placeholder.
        if not enabled or (audio is None and len(images) <= 2):
            return images, audio
        count = cycle_frames(len(images), fps)
        sound = None if audio is None else cycle_audio(audio, count, fps)
        return images[:count], sound
