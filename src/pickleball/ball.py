"""Turn per-frame ball detections into one clean path, then find where its motion breaks.

A break is an abrupt change in velocity. Every hit and every bounce is one. Deciding which is
which needs the players, so that happens in events.py.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .detections import BALL, Detections

# Speeds are in frame heights per second so they hold at any resolution.
MAX_SPEED = 4.0
JUMP_SLACK = 0.03
MAX_LINK_SECONDS = 0.35
NEW_PATH_COST = 1.5
FIT_SECONDS = 0.17
EDGE = 0.07  # this close to the picture's edge, in frame heights, a vanished ball went outside
MAX_OUTSIDE_SECONDS = 1.2
MIN_BREAK = 0.1
CLEAR_MARGIN = 0.3
NOISE_MULTIPLE = 1.8


@dataclass
class BallPath:
    times: np.ndarray
    xy: np.ndarray  # (F, 2), NaN where the ball is unknown
    seen: np.ndarray  # (F,) False where the position was filled in or is unknown
    size: np.ndarray  # (F,) apparent ball diameter in pixels, NaN where not seen


@dataclass
class Break:
    time: float
    frame: int
    xy: np.ndarray
    before: np.ndarray  # velocity in frame heights per second
    after: np.ndarray
    size: float  # apparent ball diameter in pixels
    certainty: float = 1.0  # 0 for what could be noise, 1 for an unmistakable break
    first_sight: bool = False  # the ball came into view here, so `before` is unknown
    out_of_view: bool = False  # it left the picture and came back, so the spot is a guess

    @property
    def change(self) -> np.ndarray:
        return self.after - self.before


def track_ball(dets: Detections) -> BallPath:
    """Pick the single most plausible ball path through all candidate detections.

    A dynamic program scores chains of detections. Confident, smooth chains win, and starting a
    new chain costs something, so one-off false positives are left out.
    """
    times, height = dets.times, dets.size[1]
    idx = np.flatnonzero(dets.kind == BALL)
    centres = (dets.box[idx, :2] + dets.box[idx, 2:]) / 2
    keep = ~_stationary(centres, dets.frame[idx], times, height)
    idx, centres = idx[keep], centres[keep]
    frames = dets.frame[idx]
    t = times[frames] if len(idx) else np.array([])
    conf = dets.conf[idx]

    n = len(idx)
    score = np.zeros(n)
    back = np.full(n, -1)
    # best_done[i] is the best chain ending at or before candidate i, for starting a new chain.
    best_done = np.full(n, -1)
    lo = 0
    for i in range(n):
        while t[i] - t[lo] > MAX_LINK_SECONDS:
            lo += 1
        best, prev = conf[i] - NEW_PATH_COST, -1
        first_same_frame = i
        while first_same_frame > 0 and frames[first_same_frame - 1] == frames[i]:
            first_same_frame -= 1
        if first_same_frame > 0:
            j = best_done[first_same_frame - 1]
            if score[j] + conf[i] - NEW_PATH_COST > best:
                best, prev = score[j] + conf[i] - NEW_PATH_COST, j
        for j in range(lo, first_same_frame):
            dt = t[i] - t[j]
            reach = (MAX_SPEED * dt + JUMP_SLACK) * height
            d = float(np.hypot(*(centres[i] - centres[j])))
            if d <= reach:
                s = score[j] + conf[i] - 0.6 * d / reach - 0.5 * dt
                if s > best:
                    best, prev = s, j
        score[i], back[i] = best, prev
        previous = best_done[i - 1] if i else -1
        best_done[i] = i if previous < 0 or best > score[previous] else previous

    xy = np.full((len(times), 2), np.nan)
    seen = np.zeros(len(times), dtype=bool)
    size = np.full(len(times), np.nan)
    i = best_done[-1] if n else -1
    if n and score[i] <= 0:
        i = -1
    while i >= 0:
        xy[frames[i]] = centres[i]
        seen[frames[i]] = True
        # Motion blur stretches the box one way, so the short side is the better diameter.
        size[frames[i]] = (dets.box[idx[i], 2:] - dets.box[idx[i], :2]).min()
        i = back[i]
    path = BallPath(times, xy, seen, size)
    _fill_gaps(path, dets.size)
    return path


def _stationary(centres, frames, times, height) -> np.ndarray:
    """Flag detections that sit still for seconds: spare balls, logos, light fittings."""
    flags = np.zeros(len(centres), dtype=bool)
    if not len(centres):
        return flags
    cell = max(4.0, 0.006 * height)
    groups = defaultdict(list)
    for i, c in enumerate(centres):
        groups[(int(c[0] // cell), int(c[1] // cell))].append(i)
    fps = _fps(times)
    for members in groups.values():
        m = np.array(members)
        f = frames[m]
        window = int(2.0 * fps)
        ahead = np.searchsorted(f, f + window) - np.arange(len(f))
        for k in np.flatnonzero(ahead > 0.6 * window):
            flags[m[k : k + ahead[k]]] = True
    return flags


def _fps(times) -> float:
    return 30.0 if len(times) < 2 else float(1 / np.median(np.diff(times)))


def _at_edge(p, size) -> bool:
    width, height = size
    return min(p[0], width - p[0], p[1], height - p[1]) < EDGE * height


def _fill_gaps(path: BallPath, size) -> None:
    """Fill short gaps by fitting the ball's arc: straight in x, a parabola in y."""
    height = size[1]
    known = np.flatnonzero(path.seen)
    for a, b in zip(known[:-1], known[1:], strict=True):
        if b - a < 2 or path.times[b] - path.times[a] > MAX_LINK_SECONDS:
            continue
        if b - a > 4 and _at_edge(path.xy[a], size) and _at_edge(path.xy[b], size):
            continue  # it was outside the picture, so there's no arc to see
        near = known[(known >= a - 4) & (known <= b + 4)]
        near = near[np.abs(path.times[near] - path.times[a]) < 0.6]
        t0 = path.times[a]
        gap = np.arange(a + 1, b)
        tg = path.times[gap]
        u = (tg - t0) / (path.times[b] - t0)
        straight = path.xy[a] + u[:, None] * (path.xy[b] - path.xy[a])
        path.xy[gap] = straight
        if len(near) >= 5:
            fit = np.polyfit(path.times[near] - t0, path.xy[near, 1], 2)
            residual = np.abs(np.polyval(fit, path.times[near] - t0) - path.xy[near, 1]).max()
            # A bounce inside the gap breaks the parabola. Keep the straight line then.
            if residual < 0.01 * height:
                path.xy[gap, 1] = np.polyval(fit, tg - t0)


def find_breaks(path: BallPath, size: tuple[int, int]) -> list[Break]:
    """Moments where the velocity just before and just after disagree.

    Each side gets its own curve, not a straight line. A ball near the camera seems to speed up
    smoothly, and straight lines would mistake that for a break.

    The threshold is low on purpose. events.py weighs weak breaks against the run of play.
    """
    height = size[1]
    times, xy = path.times, path.xy / height
    k = max(4, round(FIT_SECONDS * _fps(times)))
    frames, left, right = _curves(times, xy, k)
    strength = np.hypot(*(right[1] - left[1]).T)
    order = {f: n for n, f in enumerate(frames)}

    # Most frames are free flight, so the typical strength is just measurement noise.
    floor = max(MIN_BREAK, NOISE_MULTIPLE * float(np.median(strength))) if len(strength) else 0.0
    breaks = []
    remaining = np.where(strength >= floor, strength, 0.0)
    while len(remaining) and remaining.max() > 0:
        peak = int(np.argmax(remaining))
        n = _contact_frame(frames[peak], order, times, xy, k)
        fit = [(side[0][n], side[1][n]) for side in (left, right)]
        found_break = _break_at(frames[n], *fit[0], *fit[1], path, k, height)
        sure = (np.hypot(*found_break.change) - floor) / CLEAR_MARGIN
        found_break.certainty = float(np.clip(sure, 0, 1))
        breaks.append(found_break)
        for found in (n, peak):
            remaining[np.abs(times[frames] - times[frames[found]]) <= FIT_SECONDS] = 0
        remaining[peak] = 0
    breaks += _first_sights(path, np.isfinite(xy[:, 0]), k, size)
    return sorted(breaks, key=lambda b: b.time)


def _curves(times, xy, k):
    """Fit a parabola to the k+1 frames before and after every frame that has them all.

    Returns the frames, then (position, velocity) at that frame for each side.
    """
    ok = np.isfinite(xy[:, 0]).astype(int)
    total = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(k, len(times) - k)
    if not len(i):
        empty = np.empty((0, 2))
        return np.array([], int), (empty, empty), (empty, empty)
    i = i[total[i + k + 1] - total[i - k] == 2 * k + 1]
    sides = []
    for offsets in (np.arange(-k, 1), np.arange(0, k + 1)):
        rows = i[:, None] + offsets
        t = (times[rows] - times[i][:, None]) / FIT_SECONDS
        basis = np.stack([np.ones_like(t), t, t**2], axis=2)
        coef = np.linalg.pinv(basis) @ xy[rows]
        sides.append((coef[:, 0], coef[:, 1] / FIT_SECONDS))
    return i, sides[0], sides[1]


def _contact_frame(peak: int, order: dict, times, xy, k: int) -> int:
    """The split point that lets two parabolas fit the frames around a peak best."""
    lo, hi = peak - k, peak + k
    best, where = np.inf, order[peak]
    for c in range(lo + 3, hi - 2):
        if c not in order:
            continue
        misfit = 0.0
        for rows in (np.arange(lo, c + 1), np.arange(c, hi + 1)):
            t = times[rows] - times[c]
            basis = np.stack([np.ones_like(t), t, t**2], axis=1)
            coef, *_ = np.linalg.lstsq(basis, xy[rows], rcond=None)
            misfit += float(((basis @ coef - xy[rows]) ** 2).sum())
        if misfit < best:
            best, where = misfit, order[c]
    return where


def _break_at(i: int, a, va, b, vb, path: BallPath, k: int, height: int) -> Break:
    dv = vb - va
    # The two curves cross at the true moment of contact, which falls between frames.
    step = np.median(np.diff(path.times[max(0, i - k) : i + k + 1]))
    offset = float(np.clip(-np.dot(b - a, dv) / np.dot(dv, dv), -step, step))
    point = ((a + va * offset) + (b + vb * offset)) / 2
    return Break(float(path.times[i] + offset), int(i), point * height, va, vb, _size_at(path, i))


def _first_sights(path: BallPath, ok, k: int, size) -> list[Break]:
    """Places where the ball appears already moving.

    Either a server's hand hid it, or it left the picture and came back. If it left going one way
    and returned going another, someone hit it out there.
    """
    out = []
    height = size[1]
    known = np.flatnonzero(ok)
    for n, i in enumerate(known):
        last = known[n - 1] if n else None
        if last is not None and last == i - 1:
            continue
        right = _window(ok, i, 1, k)
        if len(right) < 4:
            continue
        _, after = _curve(path.times[right] - path.times[i], path.xy[right] / height)
        if np.hypot(*after) < 0.25:
            continue
        gap = path.times[i] - path.times[last] if n else np.inf
        left = _window(ok, last, -1, k) if n else []
        outside = (
            gap < MAX_OUTSIDE_SECONDS
            and len(left) >= 4
            and _at_edge(path.xy[last], size)
            and _at_edge(path.xy[i], size)
        )
        if outside:
            _, before = _curve(path.times[left] - path.times[last], path.xy[left] / height)
            middle = (path.times[last] + path.times[i]) / 2
            spot = (path.xy[last] + path.xy[i]) / 2
            ball = float(np.nanmedian([_size_at(path, last), _size_at(path, i)]))
            frame = int((last + i) // 2)
            out.append(Break(float(middle), frame, spot, before, after, ball, out_of_view=True))
        elif gap > MAX_LINK_SECONDS:
            spot = path.xy[i].copy()
            ball = _size_at(path, i)
            out.append(
                Break(
                    float(path.times[i]), int(i), spot, np.zeros(2), after, ball, first_sight=True
                )
            )
    return out


def _size_at(path: BallPath, i: int) -> float:
    near = path.size[max(0, i - 3) : i + 4]
    near = near[np.isfinite(near)]
    return float(np.median(near)) if len(near) else float("nan")


def _window(ok, i, step, k) -> np.ndarray:
    out = [i]
    j = i + step
    while len(out) <= k and 0 <= j < len(ok) and ok[j]:
        out.append(j)
        j += step
    return np.array(out)


def _curve(t, p):
    """Fit a parabola. Returns position and velocity at t=0."""
    basis = np.stack([np.ones_like(t), t, t**2], axis=1)
    coef, *_ = np.linalg.lstsq(basis, p, rcond=None)
    return coef[0], coef[1]
