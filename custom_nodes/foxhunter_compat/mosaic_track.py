"""Short-gap association of cropped masks. No full-frame tracking buffers."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, hypot, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(eq=False)
class Instance:
    label: str
    confidence: float
    x: int
    y: int
    mask: np.ndarray

    def __post_init__(self):
        import numpy as np

        # A slice into a detector output can otherwise retain an entire batch.
        self.mask = np.require(self.mask, dtype=bool, requirements=["C", "O"])

    @property
    def box(self) -> tuple[int, int, int, int]:
        h, w = self.mask.shape
        return self.x, self.y, self.x + w, self.y + h

    @property
    def center(self) -> tuple[float, float]:
        h, w = self.mask.shape
        return self.x + w / 2, self.y + h / 2


def match(a: Instance, b: Instance) -> float:
    """Mask IoU in image coordinates, independent of class and confidence."""
    import numpy as np

    x, y = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    if x2 <= x or y2 <= y:
        return 0.0
    both = np.count_nonzero(
        a.mask[y-a.y:y2-a.y, x-a.x:x2-a.x] & b.mask[y-b.y:y2-b.y, x-b.x:x2-b.x]
    )
    if not both:
        return 0.0
    return both / (np.count_nonzero(a.mask) + np.count_nonzero(b.mask) - both)


def _score(track, frame, detection):
    """Prefer predicted motion, allowing stops but rejecting implausible jumps."""
    history = reversed(track.items())
    last, a = next(history)
    b = detection
    if a.label != b.label:
        return 0.0
    h, w = a.mask.shape
    bh, bw = b.mask.shape
    similarity = min(w / bw, bw / w, h / bh, bh / h)
    if similarity < 1 / 3:
        return 0.0

    steps = frame - last
    span = max(4.0, (hypot(w, h) + hypot(bw, bh)) / 2)
    ax, ay = a.center
    bx, by = b.center
    error = hypot(bx - ax, by - ay)
    overlap = match(a, b)
    if len(track) > 1:
        before, prior = next(history)
        px, py = prior.center
        scale = steps / (last - before)
        dx, dy = round((ax - px) * scale), round((ay - py) * scale)
        predicted = Instance(a.label, a.confidence, a.x + dx, a.y + dy, a.mask)
        error = min(hypot(bx - ax - dx, by - ay - dy), error + 0.4 * span)
        overlap = max(match(predicted, b), 0.5 * overlap)

    # Grow the search radius slowly for misses; a long gap is not a license
    # to associate unrelated detections on opposite sides of the image.
    if error > span * min(2.0, 1.25 * sqrt(steps)):
        return 0.0
    return similarity * (1 + overlap) / (1 + error / span + 0.15 * (steps - 1))


def _assign(candidates):
    """Take strongest links first, never assigning a detection twice."""
    used_tracks, used_detections = set(), set()
    for score, i, j in sorted(candidates, key=lambda p: -p[0]):
        if score and i not in used_tracks and j not in used_detections:
            used_tracks.add(i)
            used_detections.add(j)
            yield i, j


def build_tracks(
    frames: list[list[Instance]], *, loop: bool, max_gap: int
) -> list[dict[int, Instance]]:
    """Associate original detections only. Dicts remain in frame order."""
    limit = max(0, max_gap) + 1
    tracks = []
    active = []
    for t, detections in enumerate(frames):
        active = [i for i in active if t - next(reversed(tracks[i])) <= limit]
        candidates = (
            (_score(tracks[i], t, det), i, j)
            for i in active for j, det in enumerate(detections)
        )
        used = set()
        for i, j in _assign(candidates):
            tracks[i][t] = detections[j]
            used.add(j)
        for j, det in enumerate(detections):
            if j not in used:
                active.append(len(tracks))
                tracks.append({t: det})

    if not loop or len(tracks) < 2:
        return tracks

    # A single identity can be split into two tracklets at the file boundary.
    # Only join disjoint time ranges; do not merge simultaneous detections.
    heads = [(i, next(iter(tr))) for i, tr in enumerate(tracks) if next(iter(tr)) < limit]
    candidates = (
        (_score(tracks[i], len(frames) + t, tracks[j][t]), i, j)
        for i in active for j, t in heads
        if len(frames) + t - next(reversed(tracks[i])) <= limit
        and next(reversed(tracks[j])) < next(iter(tracks[i]))
    )
    joined = set()
    for i, j in _assign(candidates):
        if i not in joined and j not in joined:
            tracks[j].update(tracks[i])
            tracks[i].clear()
            joined.update((i, j))
    return [track for track in tracks if track]


def _contour(a, b, w, h, t):
    """Morph in a common moving crop, avoiding a trail between endpoints."""
    import numpy as np

    if np.array_equal(a, b):
        return a.copy()

    import cv2

    def field(mask):
        resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        # Pad even a completely filled crop: distance to the outer edge must
        # stay finite for solid detector boxes.
        padded = np.pad(resized, 1)
        inside = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        outside = cv2.distanceTransform(1 - padded, cv2.DIST_L2, 3)
        return (inside - outside)[1:-1, 1:-1]

    first, second = field(a), field(b)
    result = (1 - t) * first + t * second >= 0
    if not result.any():
        # A thin or disconnected contour can vanish during the morph.
        return (first if t <= 0.5 else second) > 0
    return result


def _interpolate(a, b, t, shape):
    # Round both edges identically, including half-pixel ties on 1px masks.
    x, y, right, bottom = [floor(p + (q - p) * t + 0.5) for p, q in zip(a.box, b.box)]
    height, width = shape
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, right), min(height, bottom)
    if x2 <= x1 or y2 <= y1:
        return None
    mask = _contour(a.mask, b.mask, right - x, bottom - y, t)
    mask = mask[y1-y:y2-y, x1-x:x2-x]
    if mask.any():
        return Instance(a.label, min(a.confidence, b.confidence), x1, y1, mask)
    return None


def fill_track(
    track: dict[int, Instance], count: int, *, loop: bool, max_gap: int, shape: tuple[int, int]
) -> dict[int, Instance]:
    """Return only bounded short misses, never extrapolating from a lone hit."""
    if max_gap <= 0 or count < 3 or len(track) < 2:
        return {}
    indices = sorted(track)
    if loop:
        indices.append(count + indices[0])
    history = {}
    filled = {}
    for left, right in zip(indices, indices[1:]):
        a, b = track[left], track[right % count]
        history[left] = a
        steps = right - left
        if steps > max_gap + 1:
            history.clear()
            continue
        # Recheck compatibility: a track can move far from its start, even
        # when all of its individual within-clip updates were plausible.
        if steps > 1 and _score(history, right, b):
            for k in range(1, steps):
                new = _interpolate(a, b, k / steps, shape)
                if new is not None:
                    filled[(left + k) % count] = new
    return filled
