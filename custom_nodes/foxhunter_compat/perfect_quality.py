"""Read-only 04 seam diagnostics on the delivered, single-cycle frames and PCM."""
import cv2
import numpy as np

from .seam import gray, rgb


def _thumb(image):
    # Subsample the view *before* any CPU transfer / float conversion. Average
    # several samples per output pixel even on large ×2 deliveries.
    h, w = image.shape[:2]
    step = (max(h, w) + 479) // 480
    view = image[::step, ::step, :3].detach().cpu().float().numpy()
    if not np.isfinite(view).all():
        raise ValueError("04: 検査対象の映像に非有限値があります。")
    scale = min(1, 160 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    return rgb(cv2.resize(view, size, interpolation=cv2.INTER_AREA))


def _motion(frames, flags):
    # Compare adjacent velocity fields, not the average vector of the image:
    # subjects moving in opposite directions should not cancel each other.
    if min(frames[0].shape) < 16:
        return "動き判定外"
    flow = np.stack([cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
                     for a, b in zip(frames, frames[1:])])
    speed = np.linalg.norm(flow, axis=-1)
    active = speed.max(axis=0) > .35
    if active.mean() < .01:
        return "動き小"
    velocity = np.median(speed[:, active], axis=1)
    if velocity.max() > max(.9, 2.5 * velocity.min()):
        flags.append("急な速度変化")
    turns = []
    for a, b, va, vb in zip(flow, flow[1:], speed, speed[1:]):
        both = (va > .35) & (vb > .35)
        if both.mean() >= .01:
            cosine = np.sum(a[both] * b[both], axis=1) / (va[both] * vb[both])
            turns.append(np.degrees(np.arccos(np.clip(np.median(cosine), -1, 1))))
    if turns and max(turns) > 100:
        flags.append("急な方向転換")
    direction = f"向き差 {max(turns):.0f}°" if turns else "向き不明"
    return f"縮小時の速度 {velocity.min():.1f}–{velocity.max():.1f}px/f・{direction}"


def _video(images, cut, stride, flags):
    # RIFE places an interpolant just before each cut. Check both halves
    # against four native intervals of context on either side.
    side = 4 * stride
    window = [_thumb(images[i % len(images)])
              for i in range(cut - side - stride, cut + side + 1)]
    luma = [gray(frame) for frame in window]
    delta = []
    for i, (a, b) in enumerate(zip(window, window[1:])):
        diff = cv2.absdiff(a, b)
        tile = cv2.resize(diff, (6, 6), interpolation=cv2.INTER_AREA).mean(axis=2).max()
        delta.append((diff.mean(), abs(luma[i].mean() - luma[i + 1].mean()), tile))
    near, light, local = np.median(delta[:side] + delta[-side:], axis=0)
    across = np.array(delta[side:-side])
    jump, flash, patch = across.max(axis=0)
    # Add absolute floors (8-bit levels) so tiny changes in a still shot
    # never become a warning just because the baseline is nearly zero.
    if jump > max(4, 2.3 * near + 1):
        flags.append("映像の飛び")
    if flash > max(6, 2.5 * light + 1):
        flags.append("明るさの急変")
    if patch > max(12, 2.5 * local + 2) and patch > 1.5 * jump:
        flags.append("局所のずれ")
    if near > 1 and across[:, 0].min() < .15 * near:
        flags.append("一瞬の停止")
    motion = _motion(luma[side - 1:side + stride + 2], flags)
    return f"映像差 {jump:.1f}（周辺 {near:.1f}）・明暗 {flash:.1f}・局所 {patch:.1f}・{motion}"


def _sound(wave, cut, rate, flags):
    # Preserve channels: downmixing can cancel a click in antiphase stereo.
    width = round(.03 * rate)
    left = wave[:, cut - width:cut] if cut else wave[:, -width:]
    right = wave[:, cut:cut + width]
    sides = np.stack([part.detach().cpu().float().numpy() for part in (left, right)])
    if not np.isfinite(sides).all():
        raise ValueError("04: 検査対象の音声に非有限値があります。")
    if np.max(np.abs(sides)) < .001:
        # Silence spanning both 30 ms probes can itself be a dropout. Do
        # not flag a quiet track or a one-sided attack as a broken loop.
        span = min(round(.5 * rate), wave.shape[-1] // 2)
        if span > width and (not cut or span <= cut <= wave.shape[-1] - span):
            left = wave[:, cut - span:cut - width]
            right = wave[:, cut + width:cut + span]
            context = np.stack([part.detach().cpu().float().numpy() for part in (left, right)])
            if np.any(np.sqrt(np.mean(context ** 2, axis=-1)).min(axis=0) > .003):
                flags.append("音切れの可能性")
        return "ほぼ無音"
    step = np.abs(sides[0, :, -1] - sides[1, :, 0])
    normal = np.percentile(np.abs(np.diff(sides, axis=-1)), 99, axis=(0, 2))
    if np.any(step > np.maximum(.02, 4 * normal)):
        flags.append("クリック音")

    def rms(x):
        return np.sqrt(np.mean(x ** 2, axis=-1))

    levels = rms(sides)
    db = 20 * np.log10(levels.clip(min=1e-5))
    change = abs(db[1] - db[0])
    # Compare the innermost 5 ms on each side against BOTH surrounding
    # windows: a symmetric hole is invisible to a left/right RMS ratio. A
    # lone spike in silence is a click, not a dropout or a level change.
    edge = width // 6
    inner = np.minimum(rms(sides[0, :, -edge:]), rms(sides[1, :, :edge]))
    outer = np.stack([rms(sides[0, :, :-edge]), rms(sides[1, :, edge:])])
    audible = outer.max(axis=0) > .003
    if np.any(audible & ((inner < .1 * outer.min(axis=0)) | (change > 24))):
        flags.append("音切れ")
    elif np.any(audible & (change > 8)):
        flags.append("音量の急変")
    return f"音声段差 {step.max():.3f}・音量差 {change.max():.1f} dB"


def audit_loop(images, audio, fps, method):
    """Report likely trouble spots only. Inputs are the first three finish outputs."""
    mode = method[:1].upper()
    if mode not in ("A", "B", "C") or fps not in (24, 48):
        raise ValueError("04: 検査対象は A/B/C の24・48fpsです。")
    stride, n = int(fps / 24), len(images)
    if (images.ndim != 4 or images.shape[-1] < 3 or min(images.shape[1:3]) < 1
            or n < 10 * stride or n % stride):
        raise ValueError("04: 仕上げ後の1周分の映像を接続してください。")
    wave, rate = audio["waveform"], int(audio["sample_rate"])
    if (wave.ndim != 3 or wave.shape[0] != 1 or not wave.shape[1] or rate < 1000
            or abs(wave.shape[-1] - round(n * rate / fps)) > 1):
        raise ValueError("04: 仕上げ後の1周分の音声を接続してください。")
    cuts = [("末尾→先頭", 0)]
    if mode == "A":
        # A-only 5 and 13.5 s have a 40-frame core (see perfect_bridge).
        core = 40 if n // stride in (120, 324) else 39
        if n <= core * stride:
            raise ValueError("04 A: ブリッジの接続点がありません。")
        cuts.append((f"A 内部 {core / 24:.3f}秒", core * stride))
    # Sample the period evenly, not just its high- or low-motion endpoints.
    pairs = np.linspace(0, n - 2, num=min(16, n - 1), dtype=int)
    typical = np.median([cv2.absdiff(_thumb(images[i]), _thumb(images[i + 1])).mean()
                         for i in pairs])
    lines = [f"[04 {mode}] {n}f / {fps:g}fps・全体の差の中央値（抽出）{typical:.1f}"]
    for label, cut in cuts:
        flags = []
        video = _video(images, cut, stride, flags)
        sound = _sound(wave[0], round(cut * rate / fps), rate, flags)
        status = "要確認：" + "、".join(flags) if flags else "目立つ異常なし"
        lines.extend((f"{label}｜{status}", video, sound))
    return "\n".join(lines)
