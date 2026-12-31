"""01: bridge short audio dropouts at a splice without moving the timeline."""

import numpy as np


def _rms(frames):
    # Joint gate, not a mono downmix: opposite-polarity channels aren't silent.
    return np.sqrt(np.mean(frames ** 2, axis=-2)).max(axis=-1)


def _fade(n):
    return (.5 - .5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))[:, None]


def _bed(left, right, length, ms):
    """Borrow quiet grains, never a whole word, beat or the preceding laugh."""
    hop = 12 * ms
    donors = []
    for side in (left, right):
        # Use only complete 24 ms fragments from either side of the gap.
        count = len(side) // (2 * hop)
        if count:
            donors.extend(side[:count * 2 * hop].reshape(count, 2 * hop, 2))
    if not donors:
        return None
    grains = np.stack(donors)
    energy = _rms(grains)
    # Reject silence and isolated impacts. Prefer the quietest ambience,
    # but never amplify it, even if the two sides have very different levels.
    valid = (energy > .001) & (np.abs(grains).max(axis=(1, 2)) < 6 * energy)
    candidates = np.argsort(energy[valid])[:8]
    if not len(candidates):
        return None
    grains = grains[valid][candidates]
    level = energy[valid][candidates]
    target = min(float(np.median(level)), .012)
    grains *= np.minimum(1., target / level)[:, None, None]
    # Equal power for unrelated fragments: a linear crossfade repeatedly
    # ducks the ambience by up to 3 dB. Use one envelope for both channels.
    phase = np.linspace(0, np.pi / 2, hop, dtype=np.float32)[:, None]
    fade_out, fade_in = np.cos(phase), np.sin(phase)
    pieces = []
    for i in range((length + hop - 1) // hop):
        a = grains[i % len(grains), hop:]
        b = grains[(i + 1) % len(grains), :hop]
        pieces.append(a * fade_out + b * fade_in)
    bed = np.concatenate(pieces)[:length]
    # Correlated donors can add constructively. Do not introduce peaks.
    return bed * min(1., target / max(float(_rms(bed)), 1e-8),
                     float(np.max(np.abs(grains))) / max(float(np.max(np.abs(bed))), 1e-8))


def repair_gap(pcm, cut, rate=48000):
    """Return PCM and diagnostics. cut is the first *new audio* sample.

    The caller supplies a bounded window of the already mixed signal. Neither
    original samples outside the repair nor offsets of later sounds change.
    """
    info = {"status": "unchanged", "gap_ms": 0.0}
    ms = max(1, round(rate / 1000))
    if not 0 < cut < len(pcm):
        return pcm, info
    # Roughly 1 ms bins aligned to the cut. Under ~-62 dBFS in both
    # channels; allow a few ms of codec ringing at the exact transition.
    before = min(cut // ms, 250)
    after = min((len(pcm) - cut) // ms, 250)
    window = pcm[cut - before * ms:cut + after * ms]
    quiet = _rms(window.reshape(-1, ms, 2)) < .0008
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    spans = [(a, b) for a, b in edges if a <= before + 3 and b >= before - 3]
    if not spans:
        return pcm, info
    a, b = max(spans, key=lambda pair: pair[1] - pair[0])
    length = int(b - a) * ms
    if not rate * .010 <= length <= rate * .18:
        return pcm, info
    start = int(cut + (a - before) * ms)
    stop = start + length
    # Both sides must have sustained sound. Leave long pauses, missing
    # source tracks and lone clicks next to intentional silence alone.
    left = pcm[max(0, start - 64 * ms):start]
    right = pcm[stop:stop + 64 * ms]
    for side in (left, right):
        blocks = side[:len(side) // ms * ms].reshape(-1, ms, 2)
        if len(blocks) < 24 or np.count_nonzero(_rms(blocks) > .002) < 12:
            return pcm, info

    bed = _bed(pcm[max(0, start - 500 * ms):start], pcm[stop:stop + 500 * ms],
               length + 12 * ms, ms)
    if bed is None:
        return pcm, info
    # Short shoulders avoid clicks at the edges of the insert and soften
    # an abrupt restart *after* the guide's own 20 ms crossfade has ended.
    start -= 4 * ms
    stop += 8 * ms
    weight = np.ones((len(bed), 1), np.float32)
    weight[:4 * ms] = _fade(4 * ms)
    weight[-8 * ms:] = _fade(8 * ms)[::-1]
    out = pcm.copy()
    out[start:stop] = bed * weight + pcm[start:stop] * (1 - weight)
    return out, {"status": "repaired", "gap_ms": round(1000 * length / rate, 2)}
