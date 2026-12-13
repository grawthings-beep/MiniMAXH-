"""Bounded, single-shot BFS v1.1 guide preparation. No identity masks or video reference tokens."""
from __future__ import annotations

import numpy as np

from .extend import FPS, RATE, SPF, FF, inspect_source, run


def clip_window(frames, start_seconds, duration_seconds):
    start = round(start_seconds * FPS)
    remaining = frames - start
    count = min(remaining, round(duration_seconds * FPS)) if duration_seconds else remaining
    if start < 0 or not 5 <= count <= 362:
        raise ValueError("02: 5〜362フレームの範囲を指定してください。長い動画は duration_seconds で区間を選択。")
    # H3 accepts exactly 17k+5 frames. Hold the last frame, then discard only the padding.
    return start, count, count + (5 - count) % 17


def prepare(src, start_seconds, duration_seconds, megapixels):
    start, count, length = clip_window(src.frames, start_seconds, duration_seconds)
    scale = min(1, (min(2.0, max(0.1, megapixels))*1e6 / (src.width*src.height))**0.5)
    w, h = (max(32, round(d*scale/32)*32) for d in (src.width, src.height))
    seek = start // FPS
    vf = (f"fps={FPS},trim=start_frame={start-seek*FPS},scale={w}:{h}:flags=lanczos,"
          f"tpad=stop_mode=clone:stop={length-count}")
    raw = run(FF + ["-ss", str(seek), "-i", str(src.path), "-map", "0:v:0",
                    "-vf", vf, "-frames:v", str(length), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    if len(raw) != length*h*w*3:
        raise RuntimeError("02: 映像のフレーム数が合いません。固定24fpsのMP4を指定してください。")
    images = np.frombuffer(raw, np.uint8).reshape(length, h, w, 3)
    if count < length:
        images = images.copy()
        images[count:] = images[count-1]
    pcm = None
    if src.has_audio:
        samples = count * SPF
        pcm = np.zeros((samples, 2), np.float32)
        at = start / FPS - src.audio_offset
        pad = min(samples, max(0, round(-at * RATE)))
        if pad < samples:
            data = run(FF + ["-ss", str(max(0, at)), "-i", str(src.path), "-map", "0:a:0",
                             "-t", str((samples-pad)/RATE), "-ar", str(RATE), "-ac", "2", "-f", "f32le", "-"])
            part = np.frombuffer(data, "<f4").reshape(-1, 2)[:samples-pad]
            pcm[pad:pad+len(part)] = part
    return images, pcm, count


class FoxHunterSwapClip:
    CATEGORY = "FoxHunter/swap"
    FUNCTION = "extract"
    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("guide", "original_audio", "width", "height", "length", "keep_frames")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",),
            "start_seconds": ("FLOAT", {"default": 0., "min": 0., "max": 86400., "step": 0.01}),
            "duration_seconds": ("FLOAT", {"default": 0., "min": 0., "max": 15.08, "step": 0.01}),
            "megapixels": ("FLOAT", {"default": 0.3, "min": 0.1, "max": 2., "step": 0.05}),
        }}

    def extract(self, video, start_seconds, duration_seconds, megapixels):
        import torch
        src = inspect_source(video.get_stream_source(), 1)
        images, pcm, count = prepare(src, start_seconds, duration_seconds, megapixels)
        audio = None if pcm is None else {"waveform": torch.from_numpy(pcm.T.copy()).unsqueeze(0),
                                         "sample_rate": RATE}
        length, h, w, _ = images.shape
        return torch.from_numpy(images.copy()).float().div_(255), audio, w, h, length, count


class FoxHunterSwapPrompt:
    CATEGORY = "FoxHunter/swap"
    FUNCTION = "compose"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "character_details": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False}),
            "target_in_video": ("STRING", {"default": "the main person", "multiline": False}),
        }}

    def compose(self, character_details, target_in_video):
        details = " ".join(character_details.split()).strip(" .,") or "character"
        target = " ".join(target_in_video.split()).strip(" .,") or "the main person"
        return (
            f"body_swap: subject_definitions: <Subject 1> is the {details} shown in <Picture 1>. "
            "Use this picture for facial proportions, eyes, hairstyle, complexion, build, costume and materials. "
            f"The guide video determines the performance and setting. Replace only {target} with <Subject 1>. "
            "summary: [video generation + reference] Recreate the original shot with the replacement character. "
            f"detailed_description: [Shot 1] <Subject 1> occupies the position and scale of {target} throughout. "
            "Follow the guide frame by frame for gestures, posture, eye line, head turns, mouth movements, "
            "expression and timing. Retain the entire appearance in <Picture 1>, including face, hair, body "
            "and clothing, even on re-entry. Keep all other people, props, scenery, lighting, framing and "
            "camera motion unchanged. Maintain consistent textures and identity.",
        )
