"""File-backed extension for FoxHunter. Never pass the full source to an IMAGE socket."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import tempfile
from uuid import uuid4

import numpy as np

from . import handoff as tails

FPS = 24
RATE = 48000
SPF = RATE // FPS
BLEND = 960  # 20 ms, inside the generated overlap, not deducted from the result
FF = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4"]
ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-bf", "0",
          "-threads", "4", "-pix_fmt", "yuv420p", "-video_track_timescale", "24000"]


def run(args, *, cwd=None, timeout=None):
    proc = subprocess.run(args, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"{args[0]}: {proc.stderr.decode(errors='replace')[-1500:]}")
    return proc.stdout


def probe(path):
    # -show_streams already includes rotation side data. FFprobe 4.x in
    # community-cu128 rejects an explicit "stream_side_data" section.
    data = json.loads(run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_streams",
        "-show_entries", "format_tags=description",
        "-show_data_hash", "sha256", "-of", "json", str(path)
    ]))
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("動画トラックがありません。FoxHunter の MP4 を指定してください。")
    # Only an integer position travels between Pods. The first shot itself
    # remains at the front of the combined movie; no thumbnail or path needed.
    tag = data.get("format", {}).get("tags", {}).get("description", "")
    prefix = "FoxHunter01 anchor_end="
    if tag.startswith(prefix):
        value = tag[len(prefix):]
        if 1 <= len(value) <= 9 and value.isascii() and value.isdecimal():
            video["fox_anchor_end"] = int(value)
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
    base_size: tuple[int, int] | None = None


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


def read_video(src, width, height, *, count, end, match_rgb=False):
    # Seek on a whole second of the 24 Hz output grid. Only N scaled frames
    # cross the pipe; even an hour-long movie does not become a tensor.
    start, skip = divmod(end - count, FPS)
    # trim preserves timestamps. Without rebasing, FFmpeg may fill the initial
    # gap by repeating the first retained frame and discard the real ending.
    # Compare with the decoder's full RGB values, not swscale's fast
    # subsampled conversion (which can bias the reference by ~2 codes).
    # Keep the original sampling path for generation and legacy comparisons.
    flags = "bicubic+accurate_rnd+full_chroma_int" if match_rgb else "bicubic"
    vf = (f"fps={FPS},trim=start_frame={skip},setpts=PTS-STARTPTS,"
          f"scale={width}:{height}:flags={flags}")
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


def _anchor_end(src):
    end = src.stream.get("fox_anchor_end", 0)
    return end if 5 <= end <= src.frames else src.frames


def prepare_seam(src, frames, mode, color_match=True, color_reference="FIRST"):
    from .seam import analyze, midpoint, rgb
    h, w = frames.shape[1:3]
    scale = min(1, 384/max(w, h))
    match_rgb = color_match and color_reference != "PULSE" and src.overlap >= 5
    old = read_video(src, max(2, round(w*scale)), max(2, round(h*scale)),
                     count=src.overlap, end=src.frames, match_rgb=match_rgb)
    anchor = None
    end = _anchor_end(src)
    if color_match and color_reference == "FIRST" and end < src.frames and src.overlap >= 5:
        try:
            anchor = read_video(src, old.shape[2], old.shape[1], count=5, end=end, match_rgb=True)
        except RuntimeError:
            print("[FoxHunter] original reference unavailable; using local pairs")
    # Never swap an upscaled source's last shots for a low-res reconstruction.
    plan = analyze(old, frames, strong=mode == "STRONG", color_match=color_match,
                   anchor=anchor, color_reference=color_reference,
                   allow_earlier=w >= src.width and h >= src.height)
    first = None
    if plan.bridge:
        end = src.frames - src.overlap + plan.cut
        left = read_video(src, w, h, count=1, end=end, match_rgb=match_rgb)[0]
        original = plan.correct(rgb(frames[plan.cut]), 0)
        right = plan.correct(rgb(frames[plan.cut + 1]), 1)
        first = midpoint(left, original, right)
        plan.bridge = first is not original
    grade = (f"entry_matrix={plan.transforms[src.overlap-plan.cut].astype(float).round(3).tolist()}"
             if plan.transforms is not None else f"rgb={plan.color.tolist()}")
    if plan.tones is not None:
        grade = f"tone_rgb@32,128,224={plan.tones[-1, [32, 128, 224]].astype(float).round(2).tolist()}"
    print(f"[FoxHunter] seam={mode} cut={plan.cut}/{src.overlap} "
          f"offset={plan.offset.round(2).tolist()} {grade} "
          f"interpolated={int(plan.bridge)} color={plan.color_status}")
    return plan, first


def _video_encoding(src):
    return stream_encoding(src.stream)


def stream_encoding(stream, *, timescale=24000):
    # H3's tagged HD output is limited-range BT.709. A raw RGB pipe otherwise
    # defaults to a different YUV matrix, even if the concatenated MP4 inherits
    # the source's 709 tag. Both segments must describe the same conversion.
    encoding = ENCODE.copy()
    encoding[encoding.index("-video_track_timescale") + 1] = str(timescale)
    if stream.get("color_space") != "bt709" or stream.get("color_range") == "pc":
        return "", encoding
    # Convert pixels in scale. Set *frame* properties after format negotiation:
    # on FFmpeg 8.1 encoder flags alone can leave the tail's H.264 VUI unset.
    filters = (":out_color_matrix=bt709:out_range=tv,format=yuv420p,"
               "setparams=range=limited:colorspace=bt709")
    args = [*encoding, "-colorspace", "bt709", "-color_range", "tv"]
    for field, param in (("color_primaries", "color_primaries"), ("color_transfer", "color_trc")):
        if stream.get(field) == "bt709":
            filters += f":{param}=bt709"
            args.extend([f"-{param}", "bt709"])
    return filters, args


def _check_join_color(src, path, keep):
    """The container can report 709 even when a new SPS loses its tags."""
    expected = {"color_space": "bt709", "color_range": "tv",
                "color_primaries": "bt709", "color_transfer": "bt709"}
    if any(src.stream.get(k) != v for k, v in expected.items()):
        return
    # ffprobe seeks to the preceding keyframe; select by PTS, not list index.
    interval = f"{max(0, keep - 2) / FPS}%{(keep + 2) / FPS}"
    data = json.loads(run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
        "-read_intervals", interval, "-show_entries", "frame=best_effort_timestamp_time," +
        ",".join(expected), "-of", "json", str(path)
    ]))
    frames = {round(float(f["best_effort_timestamp_time"]) * FPS): f for f in data["frames"]}
    for index in (keep - 1, keep):
        if any(frames.get(index, {}).get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"連結後のフレーム {index} で BT.709 (TV) 色情報を確認できませんでした。")


def encode_new(path, frames, src, plan=None, first=None):
    # Stream one frame at a time; FFmpeg, not torch, restores output dimensions.
    h, w = frames.shape[1:3]
    conversion, encoding = _video_encoding(src)
    cmd = FF + ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
                "-framerate", str(FPS), "-i", "-", "-vf",
                f"scale={src.width}:{src.height}:flags=bicubic{conversion},setsar=1", *encoding, str(path)]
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


def _mix_filter(offset, before, cut, extra, index):
    """One timeline for both the bounded repair probe and the final mux."""
    sync = f"adelay={offset}S:all=1" if offset > 0 else f"atrim=start_sample={-offset}"
    return (
        f"[{index}:a:0]aresample={RATE},aformat=channel_layouts=stereo,{sync},apad,"
        f"atrim=end_sample={before},asetpts=N/SR/TB[old];"
        f"[{index+1}:a]aresample={RATE},apad,atrim=start_sample={cut}:end_sample={cut+extra+BLEND},"
        f"asetpts=N/SR/TB[new];[old][new]acrossfade=ns={BLEND}[sound]"
    )


def _join_audio(src, tmp, pcm, sample_rate, extra, repair):
    """Keep only the tail + continuation in memory, even on repeated extensions."""
    before = src.frames * SPF
    cut = src.overlap * SPF - BLEND
    offset = round(src.audio_offset * RATE)
    prior = (["-i", str(src.path)] if src.has_audio else
             ["-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo"])
    path = tmp / "new.pcm"
    pcm.astype("<f4", copy=False).tofile(path)
    new = ["-f", "f32le", "-ar", str(sample_rate), "-ac", "2", "-i", str(path)]
    info = {"status": "off" if not repair else "unchanged", "gap_ms": 0.0}
    if repair and src.has_audio and before >= RATE // 2:
        from .seam_audio import repair_gap
        # At the natural cut the guide-only fade has *already ended*. Probe
        # the actual mix on both sides, including any source AAC end padding.
        seek = max(0, before // RATE - 2)
        local = before - seek * RATE
        # After a seek into both streams, FFmpeg has already applied the
        # original start time. If audio starts later, account for the remainder.
        local_offset = max(0, offset - seek * RATE) if seek else offset
        filters = _mix_filter(local_offset, local, cut, extra, 0)
        try:
            raw = run(FF + ["-ss", str(seek), *prior, *new, "-filter_complex", filters,
                            "-map", "[sound]", "-f", "f32le", "-"], timeout=20)
        except (subprocess.TimeoutExpired, RuntimeError):
            # Seeking is optional: preserve the ordinary sequential mux if
            # an input cannot be probed near its end. Mux errors still surface.
            raw = b""
        mixed = np.frombuffer(raw, "<f4").reshape(-1, 2)
        if len(mixed) == local + extra:
            fixed, info = repair_gap(mixed, local, RATE)
            if info["status"] == "repaired":
                # Feed the repaired mix (including its lead-in) to the mux.
                # Move the 20 ms fade into unchanged audio, not the timeline.
                lead = RATE // 4
                fixed[local-lead-BLEND:].astype("<f4", copy=False).tofile(path)
                new = ["-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", str(path)]
                before, cut, extra = before - lead, 0, extra + lead
        else:
            info["status"] = "skipped"
    return [*prior, *new], _mix_filter(offset, before, cut, extra, 1), info


def join(src, images, pcm, sample_rate, target, seam_mode="OFF", *, audit=None,
         color_match=True, repair_audio=True, color_reference="FIRST"):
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
    if color_reference not in ("FIRST", "LOCAL", "PULSE"):
        raise ValueError("Invalid color reference")
    plan, first = (None, None) if seam_mode == "OFF" else prepare_seam(
        src, images, seam_mode, color_match, color_reference)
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
        if copy:
            video_args = ["-c:v", "copy", "-video_track_timescale", "24000"]
        else:
            conversion, encoding = _video_encoding(src)
            normalize = f",scale=iw:ih{conversion}" if conversion else ""
            video_args = ["-vf", f"fps={FPS}{normalize},setsar=1", *encoding]
        head = tmp / "head.mp4"
        run(FF + ["-i", str(src.path), "-map", "0:v:0", "-an", "-map_metadata", "-1",
                  *video_args, "-frames:v", str(keep), str(head)])
        if probe(head)[0].get("nb_frames") != str(keep):
            raise RuntimeError("元動画の実フレーム数が不一致です。固定24fpsのMP4を使用してください。")
        listing = tmp / "join.txt"
        listing.write_text("file head.mp4\nfile next.mp4\n", encoding="ascii")
        inputs, filters, audio_info = _join_audio(
            src, tmp, pcm, sample_rate, added * SPF, repair_audio and seam_mode != "OFF")
        metadata = ["-map_metadata", "-1"]
        anchor_end = min(keep, _anchor_end(src))
        if plan is not None and plan.reset_anchor:
            anchor_end = src.frames + added
        metadata.extend(["-metadata", f"description=FoxHunter01 anchor_end={anchor_end}"])
        if src.base_size:
            w, h = src.base_size
            metadata.extend(["-metadata", f"comment=FoxHunter01 base={w}x{h}"])
        result = tmp / "combined.mp4"
        run(FF + ["-f", "concat", "-safe", "1", "-i", listing.name, *inputs,
                  "-filter_complex", filters, "-map", "0:v:0", "-map", "[sound]", "-c:v", "copy",
                  "-c:a", "aac", "-b:a", "256k", *metadata, "-movflags", "+faststart", str(result)], cwd=tmp)
        video, audio = probe(result)
        total = src.frames + added
        if (video.get("nb_frames") != str(total) or not audio
                or any(abs(float(s["duration"]) - total / FPS) > 1/FPS for s in (video, audio))):
            raise RuntimeError("連結後の映像と音声の尺を確認できませんでした。")
        _check_join_color(src, result, keep)
        os.replace(result, target)
    if audit is not None:
        audit.update(cut=cut_index, audio=audio_info,
                     color_status=plan.color_status if plan is not None else "OFF",
                     anchor_end=anchor_end,
                     color=plan.color.round(2).tolist() if plan is not None else None)
    print(f"[FoxHunter] {src.frames} + {added} frames; overlap={src.overlap}; "
          f"source video={'copy' if copy else 'normalized'}; "
          f"audio gap={audio_info['gap_ms']}ms {audio_info['status']}")
    return copy


class FoxHunterVideoTail:
    CATEGORY = "FoxHunter/extend"
    FUNCTION = "extract"
    RETURN_TYPES = ("FOX_SOURCE", "IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("source", "guide", "guide_audio", "overlap")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "frames": ("INT", {"default": 22, "min": 1, "max": 56}),
                             "megapixels": ("FLOAT", {"default": 0.65, "min": 0.1, "max": 2.0,
                                                       "step": 0.05, "round": 0.01})},
                "optional": {"method": (["GUIDE", "MASK_39"],),
                             "handoff": (tails.options(), {"default": "MP4"}),
                             "size_mode": (["AUTO", "MP"], {"default": "AUTO",
                                            "tooltip": "AUTO: 前回の1段目に合わせる。MP: 従来のMP指定。"}),
                             "private_source": (["Load Video", *private_sources()], {
                                 "default": "Load Video",
                                 "tooltip": "再延長：更新後に前回の加工前MP4を選ぶと①より優先します。"})}}

    def extract(self, video, frames, megapixels, method="GUIDE", handoff="MP4", size_mode="AUTO",
                private_source="Load Video"):
        import torch
        from .extend_size import pick_size
        if private_source == "Load Video":
            path = video.get_stream_source()
        else:
            if private_source not in private_sources():
                raise ValueError("再延長用の原版がありません。更新して private_source を選び直してください。")
            path = private_directory() / private_source
        if not isinstance(path, (str, Path)):
            raise ValueError("Load Video からファイルを直接接続してください。")
        src = inspect_source(path, tails.FRAMES if method == "MASK_39" else frames)
        if method == "MASK_39" and src.overlap != tails.FRAMES:
            raise ValueError("MASK_39 は39枚以上の動画が必要です。短い動画には GUIDE を選択してください。")
        width, height, reason = pick_size(src.path, src.width, src.height, megapixels, size_mode)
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
                width, height, reason = hw, hh, "handoff"
        src = replace(src, method=method, handoff=handoff, base_size=(width, height))
        print(f"[FoxHunter] 01 base={width}x{height} from={reason} size_mode={size_mode}", flush=True)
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


def private_directory():
    import folder_paths
    # Not an output, temp or input path: ComfyUI must not publish these files.
    root = Path(folder_paths.get_output_directory()).resolve().parent / ".foxhunter-private"
    if root.is_symlink():
        raise ValueError("原版の保存先にシンボリックリンクは使えません。")
    return root


def private_sources():
    return sorted((p.name for p in private_directory().glob("Continue_*.mp4")
                   if p.is_file() and not p.is_symlink()), reverse=True)


class FoxHunterGuidePreview:
    """Preserve 01's ordinary preview but never cache an unfiltered guide when active."""
    CATEGORY = "FoxHunter/extend"
    FUNCTION = "preview"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "mosaic": ("FOX_MOSAIC",)},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    def preview(self, images, mosaic, prompt=None, extra_pnginfo=None):
        if mosaic.mode != "OFF":
            return {"ui": {"images": []}}
        from nodes import PreviewImage
        result = PreviewImage().save_images(images, prompt=prompt, extra_pnginfo=extra_pnginfo)
        return {"ui": result["ui"]}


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
                             "check_join": ("BOOLEAN", {"default": False}),
                             "color_match": ("BOOLEAN", {"default": True,
                                              "tooltip": "ON: 暗部・中間調・明部の差を自動検証。OFF: 従来の1枚補正。"}),
                             "repair_audio": ("BOOLEAN", {"default": True,
                                               "tooltip": "境界の短い無音を前後の静かな音で補う。尺は固定。"}),
                             "color_reference": (["FIRST", "LOCAL", "PULSE"], {"default": "FIRST",
                                                 "tooltip": "FIRST: 初回＋直前 / LOCAL: 直前のみ / PULSE: 旧短時間補正"}),
                             "mosaic": ("FOX_MOSAIC",)}}

    def save(self, source, images, audio, seam_mode="OFF", samples=None, save_handoff=True,
             check_join=False, color_match=True, repair_audio=True, color_reference="FIRST", mosaic=None):
        import folder_paths
        active = mosaic is not None and mosaic.mode != "OFF"
        prefix = "FoxHunter/Extend_Mosaic" if active else "FoxHunter/Extend"
        directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, folder_paths.get_output_directory(), source.width, source.height)
        filename = f"{name}_{counter:05}_.mp4"
        pcm = audio["waveform"][0].detach().float().cpu().numpy().T
        if pcm.shape[1] == 1:
            pcm = np.repeat(pcm, 2, axis=1)
        target = Path(directory) / filename
        audit = {}
        options = dict(seam_mode=seam_mode, audit=audit, color_match=color_match,
                       repair_audio=repair_audio, color_reference=color_reference)
        if active:
            from .mosaic_video import filter_file
            private = private_directory()
            private.mkdir(mode=0o700, exist_ok=True)
            clean = private / f"Continue_{target.stem}{uuid4().hex[:10]}.mp4"
            with tempfile.TemporaryDirectory(dir=private) as scratch:
                joined = Path(scratch) / "joined.mp4"
                join(source, images, pcm, audio["sample_rate"], joined, **options)
                mosaic_report = filter_file(joined, target, mosaic, loop=False)
                joined.replace(clean)
        else:
            join(source, images, pcm, audio["sample_rate"], target, **options)
        if samples is not None and save_handoff:
            tails.save_tail(samples, Path(filename).stem)
        movies = [{"filename": filename, "subfolder": subfolder, "type": "output"}]
        report = "01 継ぎ目検査 OFF"
        if check_join:
            from .join_quality import inspect_join
            report, preview = inspect_join(target, source, audit["cut"])
            status = audit["audio"]
            note = {"off": "OFF", "unchanged": "補正なし", "skipped": "判定外",
                    "repaired": f"約{status['gap_ms']:g}msの無音を補正"}[status["status"]]
            if source.base_size:
                report += f"\n1段目 {source.base_size[0]}×{source.base_size[1]}"
            report += f"｜色補正 {audit['color_status']}｜音声 {note}"
            if color_reference == "FIRST" and color_match and seam_mode != "OFF":
                report += f"\n次の色基準：{audit['anchor_end']/FPS:.3f}秒までの5枚"
            if preview:
                movies.append(preview)
        if active:
            report += (f"\n{mosaic_report}\n再延長：①はそのまま、更新後に② private_source で "
                       f"{clean.name} を選択。\n加工前の原版（共有注意）：{clean}")
        return {"ui": {"images": movies, "animated": (True,)}, "result": (report,)}
