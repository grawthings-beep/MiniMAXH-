"""01: audit the *encoded* linear join, not a synthetic end-to-start loop."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .extend import FF, FPS, RATE, SPF
from .perfect_quality import _motion
from .seam import gray


def _run(command):
    # Diagnostics are optional. A codec failure must not stall the queue.
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=20).stdout


def _size(source, longest):
    scale = min(1., longest / max(source.width, source.height))
    w, h = (max(2, 2 * round(d * scale / 2)) for d in (source.width, source.height))
    return w, h


def _preview(inputs, source):
    import folder_paths

    width, height = _size(source, 640)
    with tempfile.NamedTemporaryFile(dir=folder_paths.get_temp_directory(), delete=False,
                                     prefix="FoxHunter_join_", suffix=".mp4") as temp:
        path = Path(temp.name)
    try:
        _run(inputs + ["-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1",
                       "-vf", f"scale={width}:{height},setsar=1", "-c:v", "libx264",
                       "-preset", "veryfast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-y", str(path)])
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return {"filename": path.name, "subfolder": "", "type": "temp"}


def _picture(images, at, flags):
    # Unlike 04, never wrap a short source into the end of the new clip.
    side = min(5, at, len(images) - at)
    if side < 1:
        flags.append("映像不足")
        return "映像判定外"
    window = images[at - side:at + side]
    diffs = [cv2.absdiff(a, b).mean() for a, b in zip(window, window[1:])]
    # Compare channels independently: hue may shift at constant brightness.
    colors = np.abs(np.diff(window.mean(axis=(1, 2)), axis=0)).max(axis=1)
    jump, color = diffs[side - 1], colors[side - 1]
    if side < 2:
        return f"映像差 {jump:.1f}・色差 {color:.1f}・動き判定外（短尺）"
    near = np.median(np.delete(diffs, side - 1))
    if jump > max(4, 2.3 * near + 1):
        flags.append("映像の飛び")
    if near > 1 and jump < .15 * near:
        flags.append("一瞬の停止")
    if color > max(6, 2.5 * np.median(np.delete(colors, side - 1)) + 1):
        flags.append("色の急変")
    motion = _motion([gray(frame) for frame in images[at - 2:at + 2]], flags)
    return f"映像差 {jump:.1f}（周辺 {near:.1f}）・色差 {color:.1f}・{motion}"


def _audio(pcm, at, flags):
    # Retain both channels so a click or dropout on just one side is visible.
    center, radius = at * SPF, round(.03 * RATE)
    span = min(RATE // 2, center, len(pcm) - center)
    if span <= radius:
        flags.append("音声不足")
        return "音声判定外"
    sides = pcm[center - radius:center + radius].reshape(2, radius, 2)
    step = np.abs(sides[0, -1] - sides[1, 0])
    typical = np.percentile(np.abs(np.diff(sides, axis=1)), 99, axis=(0, 1))
    if np.any(step > np.maximum(.02, 4 * typical)):
        flags.append("クリック音")

    def rms(samples):
        return np.sqrt(np.mean(samples ** 2, axis=-2))

    levels = rms(sides)
    db = 20 * np.log10(levels.clip(min=1e-5))
    change = abs(db[1] - db[0])
    inner = rms(pcm[center - RATE // 200:center + RATE // 200])
    outer = np.minimum(rms(pcm[center - span:center - radius]),
                       rms(pcm[center + radius:center + span]))
    if np.any((outer > .003) & (inner < .1 * outer)):
        flags.append("音切れの可能性")
    elif np.any((levels.max(axis=0) > .003) & (change > 8)):
        flags.append("音量の急変")
    return f"音声段差 {step.max():.3f}・音量差 {change.max():.1f} dB"


def inspect_join(path, source, cut=None):
    """Return report and temporary ComfyUI clip for the selected overlap cut.

    AUTO may replace several frames *before* the guide ends. Sound continues
    to the source end, so check both transitions on the 24 Hz delivery grid.
    """
    cut = source.overlap if cut is None else cut
    splice = source.frames - source.overlap + cut
    # Integer input seek avoids rounding a fractional frame. Decode at most
    # 1–2 seconds either side of the overlap regardless of full movie length.
    start = max(0, splice // FPS - 1)
    stop = (source.frames + FPS - 1) // FPS + 1
    inputs = FF + ["-protocol_whitelist", "file", "-ss", str(start), "-t", str(stop - start),
                   "-i", str(path)]
    lines = [f"[01] 完成MP4検査・切替 {cut}/{source.overlap}・検査開始 {start}秒"]
    try:
        w, h = _size(source, 160)
        video = _run(inputs + ["-map", "0:v:0", "-vf", f"scale={w}:{h}:flags=area",
                               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        frames = np.frombuffer(video, np.uint8).reshape(-1, h, w, 3)
        audio = _run(inputs + ["-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"])
        pcm = np.frombuffer(audio, "<f4").reshape(-1, 2)
        points = ([(splice, "切替・新規動作")] if splice == source.frames else
                  [(splice, "映像切替"), (source.frames, "新規動作・音声接続")])
        for frame, label in points:
            at = frame - start * FPS
            flags = []
            visual = _picture(frames, at, flags)
            sound = _audio(pcm, at, flags)
            status = "要確認：" + "、".join(flags) if flags else "目立つ異常なし"
            lines.extend((f"{label} {frame / FPS:.3f}秒（プレビュー {at / FPS:.3f}秒）｜{status}", visual, sound))
    except Exception as exc:
        lines.append(f"検査を省略（{type(exc).__name__}）。完成MP4を確認してください。")

    try:
        preview = _preview(inputs, source)
    except Exception as exc:
        lines.append(f"プレビューを省略（{type(exc).__name__}）")
        preview = None
    report = "\n".join(lines)
    print(report, flush=True)
    return report, preview
