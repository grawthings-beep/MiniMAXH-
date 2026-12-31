"""CPU-only matching on small RGB proxies. No model, face data or external service."""
from dataclasses import dataclass

import cv2
import numpy as np


def rgb(frame):
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().float().numpy()
    return np.rint(np.clip(frame[..., :3], 0, 1) * 255).astype(np.uint8)


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def distance(a, b):
    return float(cv2.absdiff(a, b).mean())


def choose_cut(old, new):
    """k = first retained generated index. Both arrays start at the same time."""
    n = len(old)
    mismatch = [distance(a, b) for a, b in zip(old, new)]
    # Never move the transition earlier just to hide a jump *after* the guide.
    # Prefer the original if it already matches, or its reconstruction is poor.
    if n < 3 or mismatch[-1] < 3 or np.median(mismatch) > 32:
        return n

    def score(k):
        left = distance(old[k-2], old[k-1])
        cross = distance(old[k-1], new[k])
        right = distance(new[k], new[k+1])
        timing = abs(cross - (left + right) * 0.5) + 0.25 * abs(left - right)
        return mismatch[k-1] + timing + 0.45 * (n - k)

    # Keep at least two prior samples. Reject damaged reconstructions anywhere
    # in the portion that would replace the source, including sudden cuts.
    best, cost = n, score(n) * 0.75
    for k in range(n-1, 1, -1):
        if max(mismatch[k:]) > 28:
            break
        candidate = score(k)
        if mismatch[k-1] < 12 and candidate < cost:
            best, cost = k, candidate
    return best


def translation(a, b):
    """Robust global displacement; reject independent / inconsistent motion."""
    points = cv2.goodFeaturesToTrack(a, 180, 0.01, 5)
    if points is None or len(points) < 8:
        return None
    moved, ok, error = cv2.calcOpticalFlowPyrLK(a, b, points, None, maxLevel=2)
    delta = (moved - points).reshape(-1, 2)
    valid = (ok.ravel() != 0) & (error.ravel() < 28)
    if valid.sum() < 8:
        return None
    shift = np.median(delta[valid], axis=0)
    agree = valid & (np.linalg.norm(delta - shift, axis=1) < 1.6)
    if agree.sum() < max(7, len(points)*0.55):
        return None
    return shift


def move(frame, offset):
    if not np.any(offset):
        return frame
    matrix = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
    return cv2.warpAffine(frame, matrix, frame.shape[1::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


@dataclass
class Plan:
    cut: int
    offset: np.ndarray
    color: np.ndarray
    fade: int
    bridge: bool = False
    color_curve: np.ndarray | None = None
    transforms: np.ndarray | None = None
    tones: np.ndarray | None = None
    tone_weights: np.ndarray | None = None
    reset_anchor: bool = False
    color_status: str = "補正なし"

    def correct(self, frame, index):
        color = None
        if index < self.fade:
            weight = fade_weight(index / self.fade)
            frame = move(frame, self.offset * weight)
            color = self.color * weight
        if self.transforms is not None and index < len(self.transforms):
            if self.tones is not None:
                from .tone_curve import apply_tone
                entry = index - (len(self.transforms) - len(self.tone_weights))
                if entry >= 0 and self.tone_weights[entry] > 0:
                    lut = self.tones[min(entry, len(self.tones) - 1)]
                    frame = apply_tone(frame, lut * self.tone_weights[entry])
            return cv2.transform(frame, self.transforms[index])
        if self.color_curve is not None and index < len(self.color_curve):
            color = self.color_curve[index]
        if color is not None and np.any(color):
            frame = cv2.add(frame, tuple(float(x) for x in color) + (0.,))
        return frame


def fade_weight(t):
    return 1 - t*t*(3 - 2*t)


def _cast(reference, current):
    """Estimate a whole-frame RGB bias after compensating camera motion."""
    h, w = reference.shape[:2]
    offset = translation(gray(current), gray(reference))
    if offset is not None:
        if np.linalg.norm(offset) > min(h, w) * 0.08:
            return None
        current = move(current, offset)
    # Ignore warped borders and give each area one vote. Local changes
    # (a moving face, highlights, etc.) must not repaint the background.
    margin = max(1, round(min(h, w) * 0.08))
    diff = (reference.astype(np.float32) - current)[margin:-margin, margin:-margin]
    tiles = cv2.resize(diff, (12, 12), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    bias = np.median(tiles, axis=0)
    residual = abs(tiles - bias)
    if (abs(bias).max() > 18 or abs(diff - bias).mean() > 18
            or (residual.max(axis=1) < 8).mean() < 0.65):
        return None
    return bias


def _color_curve(reference, following, fade):
    """Remove the opening cast and small VAE exposure pulses, then ease out."""
    bias = []
    for frame in following[:min(fade, 4)]:
        shift = _cast(reference, frame)
        if shift is None:
            break
        bias.append(shift)
    if len(bias) < 3:
        return None
    # Require a sustained shift in the same direction. A single-frame
    # flash must not cause compensating colour changes in later frames.
    bias = np.asarray(bias)
    stable = np.median(bias, axis=0)
    if (abs(stable).max() < 1.5 or abs(bias[0]).max() < 1.5
            or bias[0] @ stable <= 0 or np.max(abs(bias - stable)) > 9):
        return None
    # A steady light ramp that merely crosses the seam is not a colour jump.
    if np.max(abs(np.diff(bias, axis=0) - bias[0])) < 1:
        return None
    curve = np.tile(stable, (fade, 1))
    curve[:len(bias)] = bias
    return curve * fade_weight(np.arange(fade)[:, None] / fade)


def analyze(old, frames, strong=False, allow_earlier=True, color_match=True, *,
            anchor=None, color_reference="FIRST"):
    n = len(old)
    h, w = old.shape[1:3]
    scale = np.array([frames.shape[2]/w, frames.shape[1]/h])
    lock = color_match and color_reference != "PULSE" and n >= 5 and len(frames)-n >= 17
    new = [cv2.resize(rgb(f), (w, h), interpolation=cv2.INTER_AREA)
           for f in frames[:n+(12 if lock else 4)]]
    plan = Plan(n, np.zeros(2), np.zeros(3), min(12 if strong else 8, len(frames)-n))
    if len(new) < n + 3 or min(h, w) < 32:
        return plan
    k = choose_cut(old, new) if allow_earlier else n
    # An early splice can mask a hard cut at the end of the guide. Never
    # carry the guide's grade onto an unrelated first unmasked frame.
    if lock and k < n and distance(old[-1], new[n]) > 45:
        k = n
    a, b = old[k-1], new[k]
    if distance(a, b) > 45 or distance(a, new[k-1]) > 36:
        plan.reset_anchor = distance(a, b) > 45
        plan.color_status = "対応不足"
        return plan
    plan.cut = k
    prev, first, second = map(gray, (a, b, new[k+1]))
    jump = translation(prev, first)
    before = translation(gray(old[k-2]), prev) if k > 1 else None
    after = translation(first, second)
    # Do not cancel a pan. Estimate expected one-frame travel using both
    # sides, falling back to a same-time guide pair for accelerating shots.
    offset = translation(gray(new[k-1]), prev)
    if jump is not None and before is not None and after is not None:
        if np.linalg.norm(before - after) < 1.5:
            offset = (before + after) * 0.5 - jump
    if offset is not None and 0.45 < np.linalg.norm(offset) < min(h, w)*(0.07 if strong else 0.04):
        aligned = move(b, offset)
        if distance(a, aligned) < distance(a, b) * 0.87:
            plan.offset = offset * scale
            b = aligned

    if color_match:
        # AUTO can splice inside the reconstructed overlap. Check both
        # transitions without applying the first correction twice.
        curve = np.zeros((n-k + plan.fade, 3))
        splice = _color_curve(a, new[k:n] if n-k >= 3 else new[k:], plan.fade)
        if splice is not None:
            curve[:plan.fade] = splice
        if k < n and (n-k >= 3 or splice is None):
            entry = _color_curve(new[n-1], new[n:], plan.fade)
            if entry is not None:
                curve[n-k:] += entry
        plan.color_curve = np.clip(curve, -18, 18)
        plan.color = plan.color_curve[0]
        if np.any(plan.color_curve):
            plan.color_status = "短時間"
        if lock:
            from .color_lock import lock_grade
            lock_grade(plan, old, new, frames, anchor if color_reference == "FIRST" else None)
    else:
        plan.color_status = "旧1枚比較"
        # Previous one-frame matcher for comparison.
        residual = a[::3, ::3].astype(np.float32) - b[::3, ::3]
        color = np.median(residual, axis=(0, 1))
        if (1.5 <= abs(color).max() <= 18 and
                (np.max(abs(residual-color), axis=2) < 9).mean() > 0.7 and
                abs(residual-color).mean() < abs(residual).mean() * 0.88):
            plan.color = color

    if strong and k > 1:
        # Trigger only for a spike relative to *both* adjacent frame speeds.
        current = gray(move(new[k], plan.offset / scale))
        typical = max(distance(gray(old[k-2]), prev), distance(first, second))
        diff = distance(prev, current)
        plan.bridge = 3 < diff < 36 and diff > 1.8 * typical + 1
    return plan


def midpoint(left, original, right):
    """Replace one frame, never insert. Reject inconsistent bidirectional flow."""
    h, w = left.shape[:2]
    s = min(1, 480/max(h, w))
    size = (round(w*s), round(h*s))
    a, b = (cv2.resize(gray(x), size, interpolation=cv2.INTER_AREA) for x in (left, right))
    grid = np.indices(a.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)

    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, 0.5, 4, 23, 4, 7, 1.5, 0)

    def warp(x, coords):
        return cv2.remap(x, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    fwd, back = flow(a, b), flow(b, a)
    moving = cv2.absdiff(a, b) > 10
    if moving.mean() < 0.01:
        return original
    error = np.linalg.norm(fwd + warp(back, grid + fwd), axis=2)
    if np.percentile(error[moving], 85) > 1.5 or np.percentile(np.linalg.norm(fwd[moving], axis=1), 95) > 0.09*min(size):
        return original
    xy = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    factor = np.float32([w/size[0], h/size[1]]) * 0.5
    l = warp(left, xy - cv2.resize(fwd, (w, h)) * factor)
    r = warp(right, xy - cv2.resize(back, (w, h)) * factor)
    if distance(l, r) > 0.55 * distance(left, right):
        return original
    mid = cv2.addWeighted(l, 0.5, r, 0.5, 0)
    worst = max(distance(left, original), distance(original, right))
    if max(distance(left, mid), distance(mid, right)) >= 0.92 * worst:
        return original
    return mid
