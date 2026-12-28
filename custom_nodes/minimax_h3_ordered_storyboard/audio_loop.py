"""CPU-only effects for 08. All positions refer to the original video's clock."""

import numpy as np


def one_cycle(samples, start, length, rate):
    """Crossfade between two takes of the *same* instant, never shorten the period."""
    left = min(start, round(rate * .35))
    right = min(samples.shape[-1] - start - length, round(rate * .35))
    if min(left, right) < round(rate * .01):
        raise ValueError("H3 audio does not cover both sides of the loop. Regenerate the sound.")
    # The body starts exactly at the original first picture. Time zero has
    # two versions: the leading copy and the one after the final picture.
    body = samples[:, start:start + length].copy()
    head = samples[:, start-left:start+right]
    tail = samples[:, start+length-left:start+length+right]
    # Avoid fading through an impact. Keep clear of the decoder edges.
    margin = min(left, right, round(rate * .02)) // 2
    width = min(round(rate * .08), left + right - 2 * margin)
    power = np.mean(head ** 2 + tail ** 2, axis=0)
    energy = np.cumsum(np.r_[0., power], dtype=np.float64)
    costs = energy[width:] - energy[:-width]
    candidates = np.arange(margin, len(costs) - margin)
    # Prefer a centered splice in uniform ambience.
    distance = np.abs(candidates + width / 2 - left) / (left + right)
    cut = candidates[np.argmin(costs[candidates] + distance * (costs.mean() * .05 + 1e-12))]
    phase = np.clip((np.arange(left + right) - cut) / (width - 1), 0., 1.)
    weight = .5 - .5 * np.cos(np.pi * phase)
    blend = tail * (1 - weight) + head * weight
    body[:, -left:] = blend[:, :left]
    body[:, :right] = blend[:, left:]
    return body


def motion_peaks(frames):
    """Small CPU optical flow, discounting overall camera translation."""
    import cv2

    def gray(frame):
        rgb = cv2.resize(frame.numpy(), (128, 80), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    speed = []
    previous = gray(frames[-1])
    for frame in frames:
        current = gray(frame)
        flow = cv2.calcOpticalFlowFarneback(previous, current, None, .5, 2, 13, 2, 5, 1.1, 0)
        flow -= np.median(flow, axis=(0, 1))
        speed.append(np.percentile(np.linalg.norm(flow, axis=2), 95))
        previous = current
    return np.maximum(0., speed - np.roll(speed, 1) - .15)


def sound_peaks(samples, rate, count):
    """Positive energy attacks on the same 24 fps timeline (channels never cancel)."""
    bounds = np.rint((np.arange(count + 1) - .5) * rate / 24).astype(int)
    # Share the fractional final frame between the first and last bins.
    bounds[0] = bounds[-1] - samples.shape[1]
    energy = np.mean(samples ** 2, axis=0)
    power = np.add.reduceat(np.roll(energy, -bounds[0]), bounds[:-1] - bounds[0])
    level = np.sqrt(power / np.diff(bounds))
    return np.maximum(0., level - np.roll(level, 1) - .001)


def sync_shift(motion, attacks):
    """Only move repeated, unambiguous coincidences. Negative advances late audio."""
    def peaks(values):
        # Retain distinct local maxima separated by at least 5 frames.
        result = np.zeros_like(values)
        strong = values > max(.25 * values.max(), 1e-6)
        for i in range(1, 5):
            strong &= (values > np.roll(values, i)) & (values >= np.roll(values, -i))
        result[strong] = 1.
        return result

    visual, sound = peaks(motion), peaks(attacks)
    if min(visual.sum(), sound.sum()) < 3:
        return 0
    # Compare all cyclic lags to reject periodic motion and competing matches.
    scores = np.array([visual @ np.roll(sound, i) for i in range(len(visual))])
    best = int(scores.argmax())
    shift = best if best <= len(visual) // 2 else best - len(visual)
    if (not 2 <= abs(shift) <= 3 or scores[best] < .8 * max(visual.sum(), sound.sum())
            or scores[best] - np.partition(scores, -2)[-2] < 2):
        return 0
    return shift


def finish(samples, rate, source, auto_sync, audio_offset_ms):
    start = round(source["loop_prefix"] * rate / 24)
    duration = source["duration"]
    result = one_cycle(samples, start, round(duration * rate), rate)
    offset = audio_offset_ms
    if auto_sync and not offset:
        count = round(duration * 24)
        first = source["loop_prefix"]
        motion = motion_peaks(source["frames"][first:first+count])
        offset = sync_shift(motion, sound_peaks(result, rate, count)) * 1000 / 24
    print(f"[h3-video-audio] LOOP: {duration:.3f}s, offset={offset:+.1f}ms "
          f"({'manual' if audio_offset_ms else 'auto' if auto_sync else 'off'})")
    return np.roll(result, round(offset * rate / 1000), axis=1) if offset else result
