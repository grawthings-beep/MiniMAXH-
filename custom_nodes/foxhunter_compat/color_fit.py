"""One conservative RGB transform per 01 overlap, learned on small CPU proxies."""
import cv2
import numpy as np


def sample_colors(old, new, temporal):
    """Return corresponding (new RGB, old - new) samples in 8-bit units, or None."""
    h, w = old.shape[:2]
    if old.shape != new.shape or min(h, w) < 32:
        return None
    a, b = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in (old, new))

    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, .5, 3, 17, 3, 5, 1.2, 0)

    # At most 40x40 correspondences per pair; reject occlusions and fast motion.
    step = max(2, (max(h, w) + 39) // 40)
    grid = np.s_[2:h-2:step, 2:w-2:step]
    xy = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)[grid]
    forward = flow(a, b)[grid]
    dest = xy + forward

    def warp(image):
        return cv2.remap(image, dest, None, cv2.INTER_LINEAR)

    valid = ((dest >= 2) & (dest < (w-2, h-2))).all(axis=2)
    valid &= np.linalg.norm(forward, axis=2) < .08 * min(h, w)
    valid &= np.linalg.norm(forward + warp(flow(b, a)), axis=2) < 1.25

    # Matching brightness alone is not evidence of a match across time.
    # Check local structure independently of a possible global colour cast.
    def detail(image):
        return cv2.addWeighted(image, 1, cv2.GaussianBlur(image, (11, 11), 2), -1, 128)

    ref, cur = detail(a), detail(b)
    if temporal:
        # A focus pull can resemble a change in contrast on fine textures.
        low, high = sorted((ref.std(), cur.std()))
        if low < max(2, .75 * high):
            return None
    valid &= cv2.absdiff(ref[grid], warp(cur)) < 12
    if valid.mean() < .55:
        return None

    def clipped(image):
        bad = ((image <= 3) | (image >= 252)).any(axis=2)
        return cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8))

    valid &= (clipped(old)[grid] == 0) & (warp(clipped(new)) == 0)
    # Compare patch colours, not the resampling blur from a slow zoom.
    target = cv2.GaussianBlur(old, (9, 9), 2)[grid][valid].astype(np.float32)
    source = warp(cv2.GaussianBlur(new, (9, 9), 2))[valid].astype(np.float32)
    delta = target - source
    good = abs(delta).max(axis=1) <= 26
    if good.sum() < max(60, .25 * valid.size, .7 * len(good)):
        return None
    return source[good], delta[good]


def _fit(pairs, model):
    # Regress the *departure* from identity, with the intercept at mid-grey.
    # Ridge then leaves unobserved colour directions close to untouched.
    src, delta = (np.concatenate(values) for values in zip(*pairs))
    x = np.column_stack(((src - 128.) / 64., np.ones(len(src))))
    weights = np.ones(len(src))
    result = np.zeros((3, 4))
    for _ in range(5):
        weighted = x.T * weights
        gram = weighted @ x + np.diag([.004, .004, .004, .001]) * weights.sum()
        rhs = weighted @ delta
        if model == "matrix":
            result = np.linalg.solve(gram, rhs).T
        else:
            for ch in range(3):
                cols = [ch, 3] if model == "gain" else [3]
                result[ch, cols] = np.linalg.solve(gram[np.ix_(cols, cols)], rhs[cols, ch])
        error = delta - x @ result.T
        weights = 1. / (1. + (error ** 2).mean(axis=1) / 16.)
    result[:, :3] /= 64.
    result[:, 3] -= 128. * result[:, :3].sum(axis=1)
    return result


def _score(pairs, transform, temporal):
    """Require useful error reduction over much of a frame and across frames."""
    gains, amounts = [], []
    for src, delta in pairs:
        predicted = src @ transform[:, :3].T + transform[:, 3]
        # Avoid chasing roughly one code value of codec noise, or treating
        # a large exposure change as a correctable colour cast.
        strength = np.median(abs(predicted).max(axis=1))
        if not 1.5 <= strength <= 18:
            gains.append(0.)
            continue
        if temporal:
            # A contrast ramp can leave median RGB unchanged. How much of
            # this same correction does each opening frame actually need?
            amounts.append((delta * predicted).sum() / (predicted ** 2).sum())
        before = abs(delta).mean(axis=1)
        after = abs(delta - predicted).mean(axis=1)
        # A small moving region, even a brightly lit one, cannot carry a vote.
        gain = np.minimum(before, 12.) - np.minimum(after, 12.)
        if (gain > .25).mean() < .55 or gain.mean() < .12 * before.mean():
            gains.append(0.)
        else:
            gains.append(gain.mean())
    if np.mean(np.asarray(gains) > .5) < (1. if temporal else .7):
        return 0.
    if temporal and np.ptp(amounts) > .35:
        return 0.
    return float(np.median(gains))


def fit_color(old, new, *, temporal=False):
    """Map new RGB to old RGB in 8-bit units for cv2.transform, or abstain.

    Normally these are all same-time overlap pairs. For a separate entry
    probe, repeat the last reference frame against consecutive new frames;
    in that case every pair must agree, including the very first one.
    """
    if len(old) != len(new) or not 3 <= len(old) <= 56:
        return None
    pairs = []
    for a, b in zip(old, new):
        pair = sample_colors(a, b, temporal)
        if pair is not None:
            pairs.append(pair)
        elif temporal:
            return None
    if len(pairs) < max(3, .65 * len(old)):
        return None
    if temporal:
        bias = np.array([np.median(delta, axis=0) for _, delta in pairs])
        steps = np.diff(bias, axis=0)
        if (np.ptp(bias, axis=0).max() > 2.5 or (steps >= 1).all(axis=0).any()
                or (steps <= -1).all(axis=0).any()):
            return None  # flash or ongoing illumination ramp

    # Hold out whole frames, not pixels from the same image. Prefer a simpler
    # map unless extra parameters buy a real improvement on unseen frames.
    train = [pair for i, pair in enumerate(pairs) if i % 3]
    best, winner = 0., None
    for model in ("offset", "gain", "matrix"):
        transform = _fit(train, model)
        if abs(transform[:, :3]).max() > .2 or abs(transform[:, 3]).max() > 32:
            continue
        score = _score(pairs[::3], transform, temporal)
        if score > best + .12 and _score(pairs, transform, temporal):
            best, winner = score, transform
    if winner is None:
        return None
    return (np.eye(3, 4) + winner).astype(np.float32)
