"""01: audit the *encoded* linear join, not a synthetic end-to-start loop."""
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .extend import FF, FPS, RATE, SPF, _video_encoding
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
    # Use the same matrix, range and output tags as the delivered MP4.
    color = _video_encoding(source)[0] if getattr(source, "stream", None) else ""
    with tempfile.NamedTemporaryFile(dir=folder_paths.get_temp_directory(), delete=False,
                                     prefix="FoxHunter_join_", suffix=".mp4") as temp:
        path = Path(temp.name)
    try:
        _run(inputs + ["-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1",
                       "-vf", f"scale={width}:{height}{color},setsar=1", "-c:v", "libx264",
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


def _regions(reference):
    # Fixed masks on the last pre-cut frame. A cast should not make the
    # affected pixels disappear from their own group. No face detector.
    y, cr, cb = cv2.split(cv2.cvtColor(reference, cv2.COLOR_RGB2YCrCb))
    h, w = y.shape
    row, col = np.ogrid[:h, :w]
    edge = (row < h / 6) | (row >= 5 * h / 6) | (col < w / 6) | (col >= 5 * w / 6)
    skin = (y >= 55) & (cr >= 133) & (cr <= 180) & (cb >= 75) & (cb <= 130)
    clothing = (row >= h / 2) & ~edge & ~skin & (y < 180)
    return {"顔/肌": skin, "衣服/影": clothing | (y < 80), "背景/外周": edge,
            "中間調": (y >= 80) & (y < 200), "ハイライト": y >= 200}


def _region_shift(delta, stable, trend, mask=None):
    valid = stable if mask is None else stable & mask
    area = stable.size if mask is None else mask.sum()
    if valid.sum() < max(16, .35 * area):
        return None
    pixels = delta[valid]
    bias = np.median(pixels, axis=0)
    # Require a coherent cast, not unrelated changes within a moving area.
    if (np.max(abs(pixels - bias), axis=1) <= 7).mean() < .55:
        return None
    channel = abs(bias).argmax()
    value = bias[channel]
    # Don't call an existing lighting ramp a new post-seam drift.
    expected = np.median(trend[..., channel][valid])
    warn = abs(value) >= 8 and abs(value - expected) >= 6
    # Order by warning first, then magnitude, for selection across tiles.
    return warn, abs(value), f"{'RGB'[channel]}{value:+.0f}"


def _tracked(reference, frame):
    """Compare the same surface after modest motion, never warp delivery."""
    h, w = reference.shape[:2]
    a, b = gray(reference), gray(frame)
    if min(h, w) < 32 or cv2.goodFeaturesToTrack(a, 12, .02, 4) is None:
        return None
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    forward = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 13, 3, 5, 1.2, 0)
    reverse = cv2.calcOpticalFlowFarneback(b, a, None, .5, 3, 13, 3, 5, 1.2, 0)
    xy = grid + forward
    error = np.linalg.norm(forward + cv2.remap(reverse, xy, None, cv2.INTER_LINEAR), axis=2)
    valid = (error < 1) & (np.linalg.norm(forward, axis=2) < min(h, w)*.13)
    valid &= ((xy >= 1) & (xy < (w-2, h-2))).all(axis=2)
    if valid.mean() < .55:
        return None
    delta = cv2.remap(frame, xy, None, cv2.INTER_LINEAR).astype(np.float32) - reference
    valid &= (abs(delta - cv2.blur(delta, (5, 5))).max(axis=2) < 7)
    valid &= (abs(delta).max(axis=2) < 40)
    return delta, valid


def _local_color(images, at, flags):
    """Estimate regional casts on the encoded 8-bit RGB proxies only."""
    if not 0 < at < len(images):
        return "局所色判定外"
    reference = images[at - 1]
    masks = _regions(reference)
    h, w = reference.shape[:2]
    ys, xs = np.linspace(0, h, 7, dtype=int), np.linspace(0, w, 7, dtype=int)
    tiles = [np.s_[a:b, c:d] for a, b in zip(ys, ys[1:]) for c, d in zip(xs, xs[1:])]
    before = max(0, at - 5)
    slope = (reference.astype(np.float32) - images[before]) / max(1, at - 1 - before)
    # Ignore repeatedly moving edges along the path to each sample. The
    # transition itself is deliberately excluded; one color step is valid.
    changes = np.zeros((h, w), np.uint8)
    next_frame = before + 1
    lines = ["局所色（推定・直前比・最大差のRGB成分、— は動き/領域不足）"]
    for offset in (0, 8, 24):
        end = at + offset
        if end >= len(images):
            lines.append(f"+{offset}f 判定外（短尺）")
            continue
        while next_frame <= min(end + 2, len(images) - 1):
            if next_frame != at:
                step = cv2.absdiff(images[next_frame], images[next_frame - 1])
                changes += cv2.morphologyEx(step.max(axis=2), cv2.MORPH_GRADIENT, None,
                                            iterations=2) > 8
            next_frame += 1
        delta = images[end].astype(np.float32) - reference
        stable = (changes <= 1) & (abs(delta - cv2.blur(delta, (5, 5))).max(axis=2) < 7)
        if stable.mean() < .7:
            match = _tracked(reference, images[end])
            if match is not None and match[1].sum() > stable.sum():
                delta, stable = match
        trend = slope * (offset + 1)
        shifts = {name: _region_shift(delta, stable, trend, mask) for name, mask in masks.items()}
        # Opposite casts can cancel even within one tonal band. Keep the
        # worst coherent tile separately instead of pooling the whole frame.
        candidates = (_region_shift(delta[t], stable[t], trend[t]) for t in tiles)
        shifts["タイル"] = max((s for s in candidates if s is not None), default=None)
        if not any(shifts.values()):
            lines.append(f"+{offset}f 判定外（動き/領域不足）")
            continue
        if any(s and s[0] for s in shifts.values()):
            flags.append("局所色の急変" if offset == 0 else f"色の戻り・ドリフト（+{offset}f）")
        values = "・".join(f"{name} {s[2] if s else '—'}" for name, s in shifts.items())
        lines.append(f"+{offset}f {values}")
    return "\n".join(lines)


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
    # +24f is inclusive even when the source ends on a whole second.
    stop = source.frames // FPS + 2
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
            local = _local_color(frames, at, flags)
            sound = _audio(pcm, at, flags)
            status = "要確認：" + "、".join(flags) if flags else "目立つ異常なし"
            lines.extend((f"{label} {frame / FPS:.3f}秒（プレビュー {at / FPS:.3f}秒）｜{status}",
                          visual, local, sound))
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
