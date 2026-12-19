"""Decide which breaks in the ball's path are hits and which are bounces.

One break on its own is often ambiguous: a hit at the far baseline barely shows, and a bounce at a
player's feet looks like a hit. The run of play settles it. Sides take turns, a ball heading to
one side bounces there or is hit there, and then it comes back. So this scores whole sequences
and keeps the best one, rather than judging breaks one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ball import BallPath, Break
from .court import FAR, NEAR, NET_Y, Court, margin_inside, on_or_near_court, other, side_of
from .detections import PADDLE, PLAYER, Detections, feet

BALL_DIAMETER = 0.074
BODY_REACH = 0.35  # how far past the body box a ball can be hit, in body heights
PADDLE_REACH = 0.2
QUIET_SECONDS = 3.0  # after this long without a play, the rally is over
SHORTEST_EXCHANGE = 0.5  # seconds two hits by the same side need between them

CLOSEST_PLAYS = 0.13  # seconds between any two plays

# Scores for the sequence search. Higher is more believable. A weak break costs more to call a
# play than to ignore, so it only counts when the run of play needs it.
PLAY = -0.6
CERTAIN = 1.5
IGNORED = -1.0
MISSED_HIT = -1.6
EARLY_RESTART = -3.0
TOUCHED_AGAIN = 0.2  # servers fiddle with the ball, so prefer their last touch
NEW_RALLY = -0.4
DIRECTION = 1.1
LANDED_OUT = -0.5
BESIDE_NET = -0.8
NET_ZONE = 0.4  # metres from the net where a landing nearly always means the ball hit it


@dataclass
class Hit:
    time: float
    frame: int
    track: int
    side: str
    ball: np.ndarray  # pixels
    position: np.ndarray  # hitter's feet in court metres
    contact_height: float  # in body heights, 0 at the feet and 1 at the top of the head
    inferred: bool = False  # not seen, but the ball came back so someone hit it


@dataclass
class Bounce:
    time: float
    frame: int
    position: np.ndarray  # court metres
    off_net: bool = False  # it hit the net and dropped


@dataclass
class _Reach:
    track: int
    side: str
    distance: float
    position: np.ndarray
    contact_height: float


@dataclass
class _Clue:
    """What one break looks like, before deciding what it is."""

    at: Break
    reaches: list[_Reach]
    bounce: float  # score as a bounce, -inf if it can't be one
    ground: np.ndarray
    leaving: float  # -1 heading to the camera, +1 heading away, after the break


def players_at(dets: Detections, court: Court, frame: int):
    """Tracked players on or around the court: (track, box, court position)."""
    out = []
    for i in dets.at(frame, PLAYER):
        if dets.track[i] < 0:
            continue
        position = court.locate(feet(dets.box[i]))
        if np.isfinite(position).all() and on_or_near_court(position):
            out.append((int(dets.track[i]), dets.box[i], position))
    return out


def find_events(
    breaks: list[Break], path: BallPath, dets: Detections, court: Court
) -> list[Hit | Bounce]:
    clues = [_read(b, path, dets, court) for b in breaks]
    plays = _best_sequence(clues)
    events: list[Hit | Bounce] = []
    previous: _Clue | None = None
    for clue, action, missed in plays:
        if missed and previous:
            hit = _infer_hit(missed, previous.at, clue.at, path, dets, court)
            if hit:
                events.append(hit)
        if isinstance(action, _Reach):
            b = clue.at
            events.append(
                Hit(
                    b.time,
                    b.frame,
                    action.track,
                    action.side,
                    b.xy,
                    action.position,
                    action.contact_height,
                )
            )
        else:
            events.append(Bounce(clue.at.time, clue.at.frame, clue.ground, off_net=action == "net"))
        previous = clue
    return events


# Sequence search


@dataclass
class _Guess:
    """One running explanation of the session so far."""

    score: float
    last: float  # time of the last play
    history: tuple | None
    before_serve: _Guess | None = None  # where to resume if that wasn't the serve after all


SERVED = -1  # bounce count right after a serve, while the server might still touch it again


def _best_sequence(clues: list[_Clue]):
    """Viterbi search over the state of play.

    A state is (side the ball is going to, bounces there so far), or None between rallies.
    Returns (clue, play, side of a missed hit just before it) in time order.
    """
    best: dict = {None: _Guess(0.0, -np.inf, None)}
    for clue in clues:
        t = clue.at.time
        step: dict = {}

        def offer(state, guess):
            if state not in step or guess.score > step[state].score:
                step[state] = guess

        for state, g in best.items():
            if state is not None and t - g.last > QUIET_SECONDS:
                state = None
            offer(
                state,
                _Guess(g.score + IGNORED * clue.at.certainty, g.last, g.history, g.before_serve),
            )
            if t - g.last < CLOSEST_PLAYS:
                continue

            def play(state_after, gain, action, missed=None, serve_from=None):
                base = serve_from or g
                offer(
                    state_after,
                    _Guess(base.score + gain, t, (base.history, clue, action, missed), serve_from),
                )

            for reach in clue.reaches:
                gain = _hit_score(clue, reach)
                going = other(reach.side)
                if state is None:
                    play((going, SERVED), gain + NEW_RALLY, reach, serve_from=g)
                    continue
                target, bounces = state
                if bounces == SERVED and reach.side != target and reach.track == _hitter(g):
                    play(state, gain + NEW_RALLY + TOUCHED_AGAIN, reach, serve_from=g.before_serve)
                if reach.side == target and bounces < 2:
                    play((going, 0), gain, reach)
                elif reach.side != target and t - g.last > SHORTEST_EXCHANGE:
                    play((going, 0), gain + MISSED_HIT, reach, missed=target)
                play((going, SERVED), gain + EARLY_RESTART, reach)

            if state is None or clue.bounce == -np.inf:
                continue
            target, bounces = state
            landed = side_of(clue.ground[1])
            beside_net = abs(clue.ground[1] - NET_Y) < NET_ZONE
            if landed == target:
                gain = clue.bounce + _carries_on(clue, target) + (BESIDE_NET if beside_net else 0)
                play((target, min(max(bounces, 0) + 1, 2)), gain, "bounce")
            if bounces != 1 and (landed != target or beside_net):
                # Into the net, then down and dribbling on the hitter's own side.
                play((target, 2), clue.bounce, "net")
            if landed != target and t - g.last > SHORTEST_EXCHANGE:
                gain = clue.bounce + _carries_on(clue, landed) + MISSED_HIT
                play((landed, 1), gain, "bounce", missed=target)
        best = step

    history = max(best.values(), key=lambda g: g.score).history
    plays = []
    while history:
        history, clue, action, missed = history
        plays.append((clue, action, missed))
    return plays[::-1]


def _hitter(g: _Guess) -> int | None:
    action = g.history[2]
    return action.track if g.before_serve and isinstance(action, _Reach) else None


def _hit_score(clue: _Clue, reach: _Reach) -> float:
    away = clue.leaving if reach.side == NEAR else -clue.leaving
    return PLAY + CERTAIN * clue.at.certainty - 1.5 * reach.distance + DIRECTION * away


def _carries_on(clue: _Clue, target: str) -> float:
    """A bounce doesn't turn the ball around. It keeps going the way it was hit."""
    return DIRECTION * (clue.leaving if target == FAR else -clue.leaving)


# Reading one break


def _read(b: Break, path: BallPath, dets: Detections, court: Court) -> _Clue:
    ground = court.locate(b.xy)
    return _Clue(
        at=b,
        reaches=_within_reach(b, dets, court),
        bounce=_bounce_score(b, ground, court),
        ground=ground,
        leaving=_direction_after(b, path, court),
    )


def _bounce_score(b: Break, ground, court: Court) -> float:
    """The ground pushes the ball up the picture and barely changes its sideways speed."""
    dx, dy = b.change
    if (
        b.first_sight
        or b.out_of_view
        or dy >= 0
        or abs(dx) > 0.8 * abs(dy)
        or not np.isfinite(ground).all()
    ):
        return -np.inf
    if not on_or_near_court(ground, 6.0, 8.0):
        return -np.inf
    score = PLAY + CERTAIN * b.certainty
    score += 0.2 if margin_inside(ground) > -0.3 else LANDED_OUT
    if np.isfinite(b.size) and b.size > 0:
        # A ball in the air lines up with ground further away than it really is.
        depth = court.depth_from_size(b.size, BALL_DIAMETER)
        gap = abs(depth - ground[1]) / court.camera_distance(max(ground[1], 0.0))
        score -= 2.0 * max(0.0, gap - 0.15)
    return score


def _direction_after(b: Break, path: BallPath, court: Court) -> float:
    """Whether the ball then shrinks (heads away) or grows (comes closer), from -1 to 1."""
    lo = np.searchsorted(path.times, b.time)
    hi = np.searchsorted(path.times, b.time + 0.45)
    rows = np.arange(lo, hi)
    rows = rows[path.seen[rows] & (path.size[rows] > 0)]
    if len(rows) < 5:
        return 0.0
    depth = court.depth_from_size(path.size[rows], BALL_DIAMETER)
    t = path.times[rows] - path.times[rows].mean()
    slope = float((t * (depth - depth.mean())).sum() / (t**2).sum())
    return float(np.clip(slope / 5.0, -1, 1))


def _within_reach(b: Break, dets: Detections, court: Court) -> list[_Reach]:
    players, frame = _players_around(b.frame, dets, court)
    paddles = [dets.box[j] for j in dets.at(frame, PADDLE)]
    out = []
    for track, box, position in players:
        height = box[3] - box[1]
        body = _distance_to_box(b.xy, box) / height
        paddle = min(
            (
                _distance_to_box(b.xy, p) / height
                for p in paddles
                if _distance_to_box((p[:2] + p[2:]) / 2, box) < BODY_REACH * height
            ),
            default=np.inf,
        )
        if body > BODY_REACH and paddle > PADDLE_REACH:
            continue
        # The picture is flat: a ball far behind a player can overlap them. Its apparent size
        # tells the two apart.
        mismatch = 0.0
        if np.isfinite(b.size) and b.size > 0:
            depth = court.depth_from_size(b.size, BALL_DIAMETER)
            mismatch = abs(depth - position[1]) / court.camera_distance(position[1])
            if mismatch > 0.45:
                continue
        out.append(
            _Reach(
                track,
                side_of(position[1]),
                min(body, paddle) + 0.5 * mismatch,
                position,
                float((box[3] - b.xy[1]) / height),
            )
        )
    return out


def _infer_hit(side, before: Break, after: Break, path, dets, court) -> Hit | None:
    """Place a hit nobody saw: where the ball came closest to a player on the side that hit it."""
    lo = int(np.searchsorted(path.times, before.time + 0.1))
    hi = int(np.searchsorted(path.times, after.time - 0.15))
    best, found = np.inf, None
    for frame in range(lo, max(hi, lo + 1), 2):
        if frame >= len(path.times):
            break
        ball = path.xy[frame] if np.isfinite(path.xy[frame, 0]) else before.xy
        penalty = 0.0 if np.isfinite(path.xy[frame, 0]) else 0.3
        for track, box, position in players_at(dets, court, frame):
            if side_of(position[1]) != side:
                continue
            height = box[3] - box[1]
            d = _distance_to_box(ball, box) / height + penalty
            if d < best:
                best = d
                found = Hit(
                    float(path.times[frame]),
                    frame,
                    track,
                    side,
                    np.array(ball),
                    position,
                    float(np.clip((box[3] - ball[1]) / height, 0, 1.4)),
                    inferred=True,
                )
    return found


def _players_around(frame: int, dets: Detections, court: Court):
    for step in (0, -1, 1, -2, 2, -3, 3):
        if 0 <= frame + step < len(dets.times):
            players = players_at(dets, court, frame + step)
            if players:
                return players, frame + step
    return [], frame


def _distance_to_box(p, box) -> float:
    dx = max(box[0] - p[0], 0, p[0] - box[2])
    dy = max(box[1] - p[1], 0, p[1] - box[3])
    return float(np.hypot(dx, dy))
