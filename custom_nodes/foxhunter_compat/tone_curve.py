"""01: estimate a shot's tonal response from tracked pairs, never from a preset."""
import cv2
import numpy as np


# The working pixels are full-range RGB, not the limited-range MP4 planes.
Y = np.float32([.2126, .7152, .0722])
CODES = np.arange(256, dtype=np.float32)


def _fit(pair):
    src, delta = pair
    levels, dy = src @ Y, delta @ Y
    points, offsets = [], []
    for left in range(0, 256, 32):
        mask = (levels >= left) & (levels < left + 32)
        if mask.sum() < max(12, .018 * len(src)):
            continue
        # Different parts of the picture should agree at the same exposure.
        bias = np.median(dy[mask])
        if np.median(abs(dy[mask] - bias)) > 3:
            continue
        tint = np.median(delta[mask] - dy[mask, None], axis=0)
        tint -= tint @ Y
        points.append(float(np.median(levels[mask])))
        offsets.append(bias + np.clip(tint, -2, 2))
    if len(points) < 4 or points[-1] - points[0] < 100:
        return None
    offsets = np.asarray(offsets)
    # Leave simple offsets to the existing matcher, and reject extreme
    # corrections or implausible slopes caused by objects crossing the frame.
    if (np.ptp(offsets @ Y) < 2 or abs(offsets).max() > 16 or
            np.max(abs(np.diff(offsets, axis=0)) / np.diff(points)[:, None]) > .48):
        return None
    # Preserve black and white, and don't extrapolate into unseen tones.
    points = [max(0, points[0] - 48), *points, min(255, points[-1] + 48)]
    lut = np.stack([np.interp(CODES, points, [0, *channel, 0])
                    for channel in offsets.T], axis=1)
    return lut.astype(np.float32)


def _wins(pair, lut, matrix):
    """Compare with both the unmodified pixels and the existing affine fit."""
    src, delta = pair
    idx = np.rint(src @ Y).astype(np.uint8)
    predicted = lut[idx]
    error = np.minimum(abs(delta - predicted), 14).mean(axis=1)
    raw = np.minimum(abs(delta), 14).mean(axis=1)
    if (raw - error > .25).mean() < .53 or error.mean() > .81 * raw.mean():
        return False
    if matrix is not None:
        baseline = src @ matrix[:, :3].T + matrix[:, 3] - src
        if error.mean() + .25 >= np.minimum(abs(delta - baseline), 14).mean():
            return False
    return raw.mean() - error.mean() > .55


def fit_tones(pairs, matrix):
    """Learn the settling frames, then freeze the curve. No per-frame auto exposure."""
    if len(pairs) < 9 or any(p is None for p in pairs[:6]):
        return None
    check = [p for p in pairs[6:] if p is not None]
    if len(check) < 3:
        return None
    curves = [_fit(p) for p in pairs[:6]]
    if any(c is None for c in curves):
        return None
    curves = np.stack(curves)
    steady = np.median(curves[3:6], axis=0)
    # Require an actual step at entry that settles, not a flash or a
    # continuing change in illumination/contrast across the boundary.
    probe = curves[:, 32:225:32] @ Y
    if (np.max(abs(np.diff(probe, axis=0))) > 6 or
            np.max(abs(probe[5] - probe[3])) > 2.5 or
            np.linalg.norm(probe[0]) < .36 * np.linalg.norm(probe[4])):
        return None
    trend = np.diff(probe, axis=0)
    if np.any((abs(probe[-1] - probe[0]) > 3) &
              (abs(probe[-1] - probe[3]) > .75) &
              (abs(trend - trend.mean(axis=0)).max(axis=0) < .9)):
        return None
    if not all(_wins(p, lut, matrix) for p, lut in zip(pairs[:4], curves[:4])):
        return None
    if sum(_wins(p, steady, matrix) for p in check) < .66 * len(check):
        return None
    curves[4] = (curves[4] + steady) * .5
    curves[5] = steady
    return curves


def apply_tone(frame, lut):
    # One shared luminance index keeps skin tones together. Work in strips;
    # neither temporary float buffers nor CPU transfers scale with duration.
    out = np.empty_like(frame)
    for row in range(0, len(frame), 128):
        block = frame[row:row + 128]
        index = cv2.transform(block, Y[None])
        shift = cv2.LUT(cv2.merge([index] * 3), lut.reshape(256, 1, 3))
        cv2.add(block, shift, dst=out[row:row + 128], dtype=cv2.CV_8U)
    return out
