"""01: distinguish a persistent grade from a short pulse or a scene change."""
import cv2
import numpy as np

from .color_fit import fit_color, sample_colors
from .tone_curve import fit_tones

IDENTITY = np.eye(3, 4, dtype=np.float32)


def _evidence(pair, matrix):
    """Median residual and robust improvement over leaving this frame alone."""
    src, delta = pair
    correction = src @ (matrix - IDENTITY)[:, :3].T + matrix[:, 3]
    errors = delta - correction
    gain = np.minimum(abs(delta), 14).mean() - np.minimum(abs(errors), 14).mean()
    return np.median(errors, axis=0), gain


def _entry(old, new, overlap):
    """Independent evidence at the first *unmasked* frame, not a second grade."""
    ref = old[-1]
    pairs = [sample_colors(ref, image, True) for image in new]
    # With rapid motion, keep only a well-established same-time correction.
    if any(p is None for p in pairs[:4]):
        return overlap, pairs
    count = 6 if all(p is not None for p in pairs[:6]) else 4
    bias = np.asarray([np.median(p[1], axis=0) for p in pairs[:count]])
    steady = np.median(bias, axis=0)
    # Refuse an emerging cast, single flash, or exposure ramp. For small
    # alternating VAE pulses, centre the samples before the temporal fit.
    steps = np.diff(bias, axis=0)
    # Reject a coherent ramp in any channel. A change in blue alone must
    # not suppress an independently measurable contrast error in red/green.
    trend = bias[-1] - bias[0]
    ramp = (abs(trend) >= 3) & (np.max(abs(steps - steps.mean(axis=0)), axis=0) < 1)
    if np.max(abs(bias - steady)) > 9 or np.any(ramp):
        return overlap, pairs

    centered = [cv2.add(frame, tuple(map(float, shift - steady)) + (0.,))
                for frame, shift in zip(new, bias)]
    trial = fit_color([ref] * len(centered), centered, temporal=True)
    check = [p for p in pairs[6:] if p is not None]
    if len(check) < 3:
        return overlap, pairs

    def score(matrix):
        if matrix is None:
            return 0.
        gains = [_evidence(p, matrix)[1] for p in check]
        return float(np.median(gains))

    prior = score(overlap)
    # An identity transition after a biased guide must not inherit its grade.
    if (trial is not None and _evidence(pairs[0], trial)[1] > .25
            and score(trial) > max(.55, prior + .35)):
        return trial, pairs
    return (overlap if prior > .25 else None), pairs


def _tiny(frame):
    """A cheap shot/illumination guard, never a second copy of the full batch."""
    from .seam import rgb
    h, w = frame.shape[:2]
    small = rgb(frame[::max(1, h//96), ::max(1, w//96)])
    return cv2.resize(small, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _weights(frames):
    """Stop carrying into a new shot. Leave a flash alone and resume afterwards."""
    views = np.stack([_tiny(frame) for frame in frames])
    means = views.mean(axis=(1, 2))
    signature = views - means[:, None, None, :]
    result = np.ones(len(views), np.float32)
    reset = False
    for i in range(1, len(views)):
        change = np.max(abs(means[i] - means[i-1]))
        texture = abs(signature[i] - signature[i-1]).mean()
        if change > 32 or texture > 38:
            recover = next((j for j in range(i+1, min(i+4, len(views)))
                            if abs(views[j] - views[i-1]).mean() < 15), None)
            if recover is not None:
                result[i:recover] = 0
            elif result[i-1] and (texture > 38 or change > 65):
                result[i:] = 0
                reset = True
                break
        # Ease out only in response to a sustained, major change of light or
        # composition. Do not pump the grade on/off with every head movement.
        if i >= 5:
            drift = np.max(abs(np.median(means[i-4:i+1], axis=0) - means[0]))
            result[i] *= np.clip((56 - drift) / 32, 0, 1)
    return result, reset


def _reference_pull(anchor, old):
    """A weak, delayed correction only for recognisably similar compositions."""
    if anchor is None or len(anchor) != 5:
        return None
    first = np.mean(anchor, axis=0)
    last = np.mean(old[-5:], axis=0)
    # Clip one is not a time-aligned pair. Never match its overall histogram
    # to an unrelated pose, changed background or a different lighting setup.
    if np.mean(abs(first-last)) > 16:
        return None
    matrix = fit_color(anchor, old[-5:], temporal=True)
    if matrix is None:
        return None
    shift = matrix - IDENTITY
    # Bound any possible RGB-cube corner shift to four 8-bit levels.
    worst = np.max(255 * abs(shift[:, :3]).sum(axis=1) + abs(shift[:, 3]))
    return shift * min(.35, 4. / max(worst, 1.))


def lock_grade(plan, old, new, frames, anchor):
    """Use overlap to estimate colour; only the retained frames get corrected."""
    n = len(old)
    retained = n - plan.cut
    overlap = fit_color(old, new[:n])
    entry, pairs = _entry(old, new[n:], overlap)
    pull = _reference_pull(anchor, old)
    weights, plan.reset_anchor = _weights(frames[n:])
    plan.tones = fit_tones(pairs, entry)
    if plan.tones is not None:
        plan.tone_weights = weights
    elif entry is None and overlap is None and pull is None:
        return  # original short pulse path, or a deliberate no-op
    # A single RGB transform per frame. Keep memory independent of resolution.
    transforms = np.tile(IDENTITY, (len(frames)-plan.cut, 1, 1))
    if retained:
        if overlap is not None:
            transforms[:retained] = overlap
        else:
            transforms[:retained, :, 3] = plan.color_curve[:retained]
    active = transforms[retained:]
    # The tone LUT replaces the entry matrix and short pulse, never stacks
    # with them. Retained guide frames and the delayed FIRST pull stay separate.
    if plan.tones is None and entry is not None:
        active[:] = entry
        # Correct only the short residual pulse on top of the persistent fit.
        for i, p in enumerate(pairs[:4]):
            if p is not None:
                delta, _ = _evidence(p, entry)
                if np.max(abs(delta)) <= 7:
                    active[i, :, 3] += delta * (1 - (i / 4)**2)
    elif plan.tones is None and overlap is None:
        active[:plan.fade, :, 3] = plan.color_curve[retained:]
    if pull is not None:
        ramp = np.minimum(np.arange(len(active), dtype=np.float32)/24, 1.)
        active += ramp[:, None, None] * pull
    active[:] = IDENTITY + weights[:, None, None] * (active - IDENTITY)
    plan.transforms = transforms
    plan.color_status = ("重複%d枚" % n if overlap is not None else "重複補正なし")
    plan.color_status += (" / 階調補正" if plan.tones is not None
                          else " / 新規照合" if entry is not None and entry is not overlap
                          else " / 維持" if entry is not None else " / 持続なし")
    if pull is not None:
        plan.color_status += " / 初回基準"
    if plan.reset_anchor:
        plan.color_status += " / カットで解除"
