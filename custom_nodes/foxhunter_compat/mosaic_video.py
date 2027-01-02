"""File-backed 01/05 export. The only video stream we publish comes from emit()."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .extend import FF, probe, stamp, stream_encoding


@contextmanager
def _pipe(command, *, write=False):
    # A consumer can abort on the first frame. Never wait for an FFmpeg
    # producer blocked on a full pipe, or buffer a long video's stderr in RAM.
    pipes = {"stdin" if write else "stdout": subprocess.PIPE}
    with tempfile.TemporaryFile() as log, subprocess.Popen(command, stderr=log, **pipes) as proc:
        try:
            with (proc.stdin if write else proc.stdout) as stream:
                yield stream
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            log.seek(max(0, log.tell() - 1500))
            raise RuntimeError(f"{command[0]}: {log.read().decode(errors='replace')}")


def _timeline(path, video):
    from .mosaic import _check
    # avg_frame_rate == r_frame_rate alone does NOT prove CFR. Check every
    # presentation timestamp in display order, allowing time-base rounding.
    message = "固定fpsのMP4が必要です。可変fps（VFR）や時刻の欠落は変換せず停止します。"
    try:
        rate = Fraction(video["avg_frame_rate"])
        tick = Fraction(video["time_base"])
        if not 0 < rate <= 240 or tick <= 0:
            raise ValueError
    except (ValueError, KeyError, ZeroDivisionError):
        raise ValueError(message) from None
    step = 1 / (rate * tick)
    count = 0
    args = ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
            "-show_entries", "frame=best_effort_timestamp", "-of", "default=nw=1", str(path)]
    with _pipe(args) as lines:
        for line in lines:
            if not line.startswith(b"best_effort_timestamp="):
                continue  # codec side data
            if count % 32 == 0:
                _check()
            try:
                pts = int(line.split(b"=")[1])
            except ValueError:
                raise ValueError(message) from None
            if not count:
                first = pts
            if abs((pts - first) * step.denominator - count * step.numerator) >= step.denominator:
                raise ValueError(message)
            count += 1
    if not count or int(video.get("nb_frames", count)) != count:
        raise ValueError(message)
    return count, rate


def _size(video):
    w, h = video["width"], video["height"]
    rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), 0)
    if rotation % 90 or min(w, h) < 2 or w % 2 or h % 2 or w * h > 4096 * 2304:
        raise ValueError("縦横が偶数の4K以下の動画（回転は90°単位）を指定してください。")
    if video.get("color_transfer") in ("smpte2084", "arib-std-b67"):
        raise ValueError("HDRは非対応です。SDRに変換してから実行してください。")
    return (h, w) if rotation % 180 else (w, h)  # FFmpeg autorotate


def _transcode(path, result, video, count, rate, mosaic, loop):
    from .mosaic import process_frames
    w, h = _size(video)
    source = ["-protocol_whitelist", "file", "-i", str(path)]
    decode = FF + source + ["-map", "0:v:0", "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    # The normal 01 encoder's 24000 timescale cannot express e.g. 30000/1001.
    timescale = rate.numerator * 1000 if rate.denominator == 1 else rate.numerator
    conversion, encoding = stream_encoding(video, timescale=timescale)
    encode = FF + ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
                   "-framerate", str(rate), "-i", "-", *source, "-map", "0:v:0", "-map", "1:a?",
                   "-map_metadata", "-1", "-map_chapters", "-1", "-vsync", "0",
                   "-vf", f"scale=iw:ih{conversion}", *encoding, "-c:a", "copy",
                   "-movflags", "+faststart", str(result)]
    received = sent = 0
    size = h * w * 3
    with _pipe(decode) as reader, _pipe(encode, write=True) as writer:
        def frames():
            nonlocal received
            while block := reader.read(size):
                if len(block) != size or received >= count:
                    raise RuntimeError("入力フレーム数または解像度が一致しません。")
                received += 1
                yield np.frombuffer(block, np.uint8).reshape(h, w, 3)

        def emit(frame):
            nonlocal sent
            if sent >= count or frame.shape != (h, w, 3) or frame.dtype != np.uint8:
                raise RuntimeError("モザイク処理後のフレームが不正です。")
            writer.write(np.ascontiguousarray(frame).data)
            sent += 1

        report = process_frames(frames(), count, mosaic, loop=loop, emit=emit)
        if received != count or sent != count or reader.read(1):
            raise RuntimeError("モザイク処理のフレーム数が一致しません。")
    return report


def filter_file(path, target, mosaic, *, loop):
    if mosaic is None or mosaic.mode == "OFF":
        raise ValueError("モザイク OFF では保存しません。モードを選択してください。")
    if target.exists():
        raise FileExistsError(target)
    before = stamp(path)
    video, audio = probe(path)
    size = _size(video)
    count, rate = _timeline(path, video)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".mosaic-") as scratch:
        result = Path(scratch) / "filtered.mp4"
        report = _transcode(path, result, video, count, rate, mosaic, loop)
        out, sound = probe(result)
        if (stamp(path) != before or _size(out) != size or out.get("nb_frames") != str(count)
                or Fraction(out["avg_frame_rate"]) != rate or bool(audio) != bool(sound)):
            raise RuntimeError("入力変更または書き出し後の映像・音声の不一致により保存を中止しました。")
        if audio:
            def offset(a, v):
                return float(a.get("start_time", 0)) - float(v.get("start_time", 0))

            if (audio["codec_name"] != sound["codec_name"]
                    or abs(offset(audio, video) - offset(sound, out)) > .002
                    or abs(float(audio["duration"]) - float(sound["duration"])) > .002):
                raise RuntimeError("元の音声の長さ・同期を確認できないため保存を中止しました。")
        result.replace(target)
    return f"{report}\n{size[0]}×{size[1]}・{rate} fps・全{count}枚・音声{'維持' if audio else 'なし'}"


class FoxHunterMosaicVideo:
    CATEGORY = "FoxHunter/mosaic"
    FUNCTION = "save"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "mosaic": ("FOX_MOSAIC",),
                             "loop": ("BOOLEAN", {"default": False,
                                      "tooltip": "ループ素材のみON。末尾と冒頭をまたいで追跡します。"})}}

    def save(self, video, mosaic, loop=False):
        import folder_paths
        path = video.get_stream_source()
        if not isinstance(path, (str, Path)) or Path(path).suffix.lower() != ".mp4":
            raise ValueError("Load Video から既存の MP4 ファイルを直接接続してください。")
        if hasattr(video, "get_active_trim_window") and any(video.get_active_trim_window()):
            raise ValueError("切り抜きは非対応です。Load Video を直接接続してください。")
        path = Path(path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("MP4 ファイルを直接選択してください。")
        directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            "FoxHunter/AutoMosaic", folder_paths.get_output_directory())
        target = Path(directory) / f"{name}_{counter:05}_.mp4"
        report = filter_file(path, target, mosaic, loop=loop)
        movie = {"filename": target.name, "subfolder": subfolder, "type": "output"}
        return {"ui": {"images": [movie], "animated": (True,)}, "result": (report,)}
