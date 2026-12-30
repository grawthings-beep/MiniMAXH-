"""File-backed extension for FoxHunter. Never pass the full source to an IMAGE socket."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import handoff as tails

FPS = 24
RATE = 48000
SPF = RATE // FPS
BLEND = 960  # 20 ms, inside the generated overlap, not deducted from the result
FF = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4"]
ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-bf", "0",
          "-threads", "4", "-pix_fmt", "yuv420p", "-video_track_timescale", "24000"]


def run(args, *, cwd=None):
    proc = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"{args[0]}: {proc.stderr.decode(errors='replace')[-1500:]}")
    return proc.stdout


def probe(path):
    data = json.loads(run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_streams",
        "-show_data_hash", "sha256", "-of", "json", str(path)
    ]))
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("動画トラックがありません。FoxHunter の MP4 を指定してください。")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    return video, audio


@dataclass(frozen=True)
class Source:
    path: Path
    stamp: tuple
    width: int
    height: int
    frames: int
    overlap: int
    has_audio: bool
    audio_offset: float
    stream: dict
    method: str = "GUIDE"
    handoff: str = "MP4"


def stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def inspect_source(path, requested):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in (".mp4", ".mov", ".m4v"):
        raise ValueError("前の動画には MP4 / MOV ファイルを指定してください。")
    before = stamp(path)
    v, a = probe(path)
    width, height = v["width"], v["height"]
    if width % 2 or height % 2 or width * height > 4096 * 2304:
        raise ValueError("元動画は縦横が偶数の 4K 以下にしてください。")
    if any(side.get("rotation", 0) for side in v.get("side_data_list", [])):
        raise ValueError("回転情報を映像に反映した MP4 に変換してください。")
    frames = round(float(v.get("duration", 0)) * FPS)
    if frames < 1:
        raise ValueError("元動画の尺が取得できません。")
    n = max(k for k in (1, 5, 22, 39, 56) if k <= min(max(requested, 1), frames))
    offset = float((a or {}).get("start_time", 0)) - float(v.get("start_time", 0))
    return Source(path, before, width, height, frames, n, a is not None, offset, v)


def read_video(src, width, height, *, count, end):
    # Seek on a whole second of the 24 Hz output grid. Only N scaled frames
    # cross the pipe; even an hour-long movie does not become a tensor.
    start, skip = divmod(end - count, FPS)
    # trim preserves timestamps. Without rebasing, FFmpeg may fill the initial
    # gap by repeating the first retained frame and discard the real ending.
    vf = (f"fps={FPS},trim=start_frame={skip},setpts=PTS-STARTPTS,"
          f"scale={width}:{height}:flags=bicubic")
    raw = run(FF + ["-ss", str(start), "-i", str(src.path), "-map", "0:v:0", "-vf", vf,
                    "-frames:v", str(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    if len(raw) != count * height * width * 3:
        raise RuntimeError("末尾フレーム数が一致しません。固定24fpsのMP4を指定してください。")
    return np.frombuffer(raw, np.uint8).reshape(count, height, width, 3)


def read_tail(src, width, height):
    images = read_video(src, width, height, count=src.overlap, end=src.frames)
    audio = None
    if src.has_audio and src.overlap > 1:
        samples = src.overlap * SPF
        audio = np.zeros((samples, 2), np.float32)
        at = (src.frames - src.overlap) / FPS - src.audio_offset
        pad = min(samples, max(0, round(-at * RATE)))
        if pad < samples:
            raw_audio = run(FF + ["-ss", str(max(at, 0)), "-i", str(src.path), "-map", "0:a:0",
                                  "-t", str((samples - pad) / RATE), "-ar", str(RATE),
                                  "-ac", "2", "-f", "f32le", "-"])
            pcm = np.frombuffer(raw_audio, "<f4").reshape(-1, 2)[:samples - pad]
            audio[pad:pad+len(pcm)] = pcm
    return images, audio


def prepare_seam(src, frames, mode):
    from .seam import analyze, midpoint, rgb
    h, w = frames.shape[1:3]
    scale = min(1, 384/max(w, h))
    old = read_video(src, max(2, round(w*scale)), max(2, round(h*scale)),
                     count=src.overlap, end=src.frames)
    # Never swap an upscaled source's last shots for a low-res reconstruction.
    plan = analyze(old, frames, strong=mode == "STRONG",
                   allow_earlier=w >= src.width and h >= src.height)
    first = None
    if plan.bridge:
        end = src.frames - src.overlap + plan.cut
        left = read_video(src, w, h, count=1, end=end)[0]
        original = plan.correct(rgb(frames[plan.cut]), 0)
        right = plan.correct(rgb(frames[plan.cut + 1]), 1)
        first = midpoint(left, original, right)
        plan.bridge = first is not original
    print(f"[FoxHunter] seam={mode} cut={plan.cut}/{src.overlap} "
          f"offset={plan.offset.round(2).tolist()} rgb={plan.color.tolist()} "
          f"interpolated={int(plan.bridge)}")
    return plan, first


def encode_new(path, frames, src, plan=None, first=None):
    # Stream one frame at a time; FFmpeg, not torch, restores output dimensions.
    h, w = frames.shape[1:3]
    cmd = FF + ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
                "-framerate", str(FPS), "-i", "-", "-vf",
                f"scale={src.width}:{src.height}:flags=bicubic,setsar=1", *ENCODE, str(path)]
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log) as proc:
        try:
            with proc.stdin:
                for i, frame in enumerate(frames):
                    if hasattr(frame, "detach"):
                        frame = frame.detach().cpu().float().numpy()
                    pixels = np.rint(np.clip(frame[..., :3], 0, 1) * 255).astype(np.uint8)
                    if plan is not None:
                        pixels = first if i == 0 and first is not None else plan.correct(pixels, i)
                    proc.stdin.write(pixels.tobytes())
        except BrokenPipeError:
            pass
        if proc.wait():
            log.seek(0)
            raise RuntimeError(log.read().decode(errors="replace")[-1500:])


def can_copy(src, new):
    v = src.stream
    return (v["codec_name"] == "h264" and v.get("pix_fmt") == "yuv420p"
            and not v.get("has_b_frames") and v.get("extradata_hash")
            and v["extradata_hash"] == new.get("extradata_hash")
            and v.get("nb_frames") == str(src.frames)
            and Fraction(v["r_frame_rate"]) == Fraction(v["avg_frame_rate"]) == FPS)


def join(src, images, pcm, sample_rate, target, seam_mode="OFF", *, audit=None):
    """Write an atomic MP4. images and stereo pcm include the guide at t=0."""
    if stamp(src.path) != src.stamp:
        raise RuntimeError("元動画が変更されました。選び直して実行してください。")
    added = len(images) - src.overlap
    if added <= 0 or pcm.ndim != 2 or pcm.shape[1] != 2 or not len(pcm):
        raise ValueError("生成した映像または音声が不足しています。")
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    if seam_mode not in ("OFF", "AUTO", "STRONG"):
        raise ValueError("Invalid seam mode")
    plan, first = (None, None) if seam_mode == "OFF" else prepare_seam(src, images, seam_mode)
    cut_index = src.overlap if plan is None else plan.cut
    # Only the video cut moves. Keep source audio through the full original
    # duration, including silent sources; both tracks stay on the same grid.
    keep = src.frames - (src.overlap - cut_index)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".extend-") as scratch:
        tmp = Path(scratch)
        tail = tmp / "next.mp4"
        encode_new(tail, images[cut_index:], src, plan, first)
        new, _ = probe(tail)
        copy = can_copy(src, new)
        # Both video-only tracks have exactly the same time base. Do not use
        # the source container duration (it may include extra AAC padding).
        video_args = (["-c:v", "copy", "-video_track_timescale", "24000"] if copy else
                      ["-vf", f"fps={FPS},setsar=1", *ENCODE])
        head = tmp / "head.mp4"
        run(FF + ["-i", str(src.path), "-map", "0:v:0", "-an", "-map_metadata", "-1",
                  *video_args, "-frames:v", str(keep), str(head)])
        if probe(head)[0].get("nb_frames") != str(keep):
            raise RuntimeError("元動画の実フレーム数が不一致です。固定24fpsのMP4を使用してください。")
        listing = tmp / "join.txt"
        listing.write_text("file head.mp4\nfile next.mp4\n", encoding="ascii")
        pcm.astype("<f4", copy=False).tofile(tmp / "new.pcm")
        # Crossfade *before* the cut, using the last 20 ms of the generated
        # guide audio. The first new sample stays aligned with the new picture.
        before = src.frames * SPF
        extra = added * SPF
        cut = src.overlap * SPF - BLEND
        offset = round(src.audio_offset * RATE)
        prior = (["-i", str(src.path)] if src.has_audio else
                 ["-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo"])
        sync = f"adelay={offset}S:all=1" if offset > 0 else f"atrim=start_sample={-offset}"
        filters = (
            f"[1:a:0]aresample={RATE},aformat=channel_layouts=stereo,{sync},apad,"
            f"atrim=end_sample={before},asetpts=N/SR/TB[old];"
            f"[2:a]aresample={RATE},apad,atrim=start_sample={cut}:end_sample={cut+extra+BLEND},"
            f"asetpts=N/SR/TB[new];[old][new]acrossfade=ns={BLEND}[sound]"
        )
        result = tmp / "combined.mp4"
        run(FF + ["-f", "concat", "-safe", "1", "-i", listing.name, *prior,
                  "-f", "f32le", "-ar", str(sample_rate), "-ac", "2", "-i", str(tmp / "new.pcm"),
                  "-filter_complex", filters, "-map", "0:v:0", "-map", "[sound]", "-c:v", "copy",
                  "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(result)], cwd=tmp)
        video, audio = probe(result)
        total = src.frames + added
        if (video.get("nb_frames") != str(total) or not audio
                or any(abs(float(s["duration"]) - total / FPS) > 1/FPS for s in (video, audio))):
            raise RuntimeError("連結後の映像と音声の尺を確認できませんでした。")
        os.replace(result, target)
    if audit is not None:
        audit["cut"] = cut_index
    print(f"[FoxHunter] {src.frames} + {added} frames; overlap={src.overlap}; "
          f"source video={'copy' if copy else 'normalized'}")
    return copy


class FoxHunterVideoTail:
    CATEGORY = "FoxHunter/extend"
    FUNCTION = "extract"
    RETURN_TYPES = ("FOX_SOURCE", "IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("source", "guide", "guide_audio", "overlap")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "frames": ("INT", {"default": 22, "min": 1, "max": 56}),
                             "megapixels": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 2.0})},
                "optional": {"method": (["GUIDE", "MASK_39"],),
                             "handoff": (tails.options(), {"default": "MP4"})}}

    def extract(self, video, frames, megapixels, method="GUIDE", handoff="MP4"):
        import torch
        path = video.get_stream_source()
        if not isinstance(path, (str, Path)):
            raise ValueError("Load Video からファイルを直接接続してください。")
        src = inspect_source(path, tails.FRAMES if method == "MASK_39" else frames)
        if method == "MASK_39" and src.overlap != tails.FRAMES:
            raise ValueError("MASK_39 は39枚以上の動画が必要です。短い動画には GUIDE を選択してください。")
        src = replace(src, method=method, handoff=handoff)
        scale = min(1, (max(0.1, min(2, megapixels))*1e6 / (src.width*src.height))**0.5)
        width, height = (max(32, round(d * scale / 32) * 32) for d in (src.width, src.height))
        if handoff != "MP4":
            if method != "MASK_39":
                raise ValueError("Handoff利用時は MASK_39 を選択してください。")
            hw, hh = tails.read_tail(handoff, dimensions_only=True)
            if (min(hw, hh) < 32 or hw % 32 or hh % 32
                    or abs(hw * src.height / (hh * src.width) - 1) > 0.08):
                raise ValueError("元動画と Handoff の縦横比が違います。MP4 または対応するデータを選択してください。")
            # A Final handoff can be larger than the first pass. Keep its name
            # for the matching refinement pass, not its VRAM footprint here.
            if hw * hh <= megapixels * 1e6 + 16 * (hw + hh):
                width, height = hw, hh
        images, pcm = read_tail(src, width, height)
        audio = None if pcm is None else {
            "waveform": torch.from_numpy(pcm.T.copy()).unsqueeze(0), "sample_rate": RATE}
        return src, torch.from_numpy(images.copy()).float().div_(255), audio, src.overlap


class FoxHunterExtendPlan:
    CATEGORY = "FoxHunter/extend"
    FUNCTION = "plan"
    RETURN_TYPES = ("INT", "INT", "BOOLEAN")
    RETURN_NAMES = ("width", "height", "run_refine")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": ("FOX_SOURCE",), "guide": ("IMAGE",),
            "enabled": ("BOOLEAN", {"default": True}),
            "max_mp": ("FLOAT", {"default": 1.6, "min": 0.1, "max": 4.0, "step": 0.05,
                                 "tooltip": "2段目の目標MP上限。出力MP4は元動画と同じ寸法。"}),
        }, "optional": {"profile": ("FOX_LINEAR",)}}

    def plan(self, source, guide, enabled, max_mp, profile=None):
        h, w = guide.shape[1:3]
        if profile is not None and profile.enabled:
            max_mp = profile.max_mp
        # Match the source, never multiply the previous extension's resolution.
        scale = min(1., (max_mp * 1e6 / (source.width * source.height)) ** .5)
        width, height = (max(32, round(d * scale / 32) * 32) for d in (source.width, source.height))
        active = enabled and width >= w and height >= h and (width, height) != (w, h)
        if not active:
            width, height = w, h
        print(f"[FoxHunter] Extend LBH={'ON' if active else 'SKIP'}: {w}x{h} -> {width}x{height}; "
              f"MP4={source.width}x{source.height}", flush=True)
        return width, height, active


class FoxHunterExtendSelect:
    """A single lazy gate upstream of both decoders and the next handoff."""
    CATEGORY = "FoxHunter/extend"
    FUNCTION = "select"
    RETURN_TYPES = ("LATENT",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"run_refine": ("BOOLEAN", {"forceInput": True}),
                             "baseline": ("LATENT",), "refined": ("LATENT", {"lazy": True})}}

    def check_lazy_status(self, run_refine, baseline, refined=None):
        return ["refined"] if run_refine and refined is None else []

    def select(self, run_refine, baseline, refined=None):
        if not run_refine:
            return (baseline,)
        if refined is None:
            raise ValueError("Missing FoxHunter refinement")
        before, sound = baseline["samples"].tensors
        after, refined_sound = refined["samples"].tensors
        if before.shape[:3] != after.shape[:3] or sound.shape != refined_sound.shape:
            raise ValueError("Upscale changed the H3 video or audio length")
        return (refined,)


class FoxHunterAppendVideo:
    CATEGORY = "FoxHunter/extend"
    FUNCTION = "save"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source": ("FOX_SOURCE",), "images": ("IMAGE",), "audio": ("AUDIO",)},
                "optional": {"seam_mode": (["OFF", "AUTO", "STRONG"], {"default": "OFF"}),
                             "samples": ("LATENT",), "save_handoff": ("BOOLEAN", {"default": True}),
                             "check_join": ("BOOLEAN", {"default": False})}}

    def save(self, source, images, audio, seam_mode="OFF", samples=None, save_handoff=True, check_join=False):
        import folder_paths
        directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            "FoxHunter/Extend", folder_paths.get_output_directory(), source.width, source.height)
        filename = f"{name}_{counter:05}_.mp4"
        pcm = audio["waveform"][0].detach().float().cpu().numpy().T
        if pcm.shape[1] == 1:
            pcm = np.repeat(pcm, 2, axis=1)
        target = Path(directory) / filename
        audit = {}
        join(source, images, pcm, audio["sample_rate"], target, seam_mode, audit=audit)
        if samples is not None and save_handoff:
            tails.save_tail(samples, Path(filename).stem)
        movies = [{"filename": filename, "subfolder": subfolder, "type": "output"}]
        report = "01 継ぎ目検査 OFF"
        if check_join:
            from .join_quality import inspect_join
            report, preview = inspect_join(target, source, audit["cut"])
            if preview:
                movies.append(preview)
        return {"ui": {"images": movies, "animated": (True,)}, "result": (report,)}
