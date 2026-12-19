"""Group hits and bounces into rallies, judge every shot, and decide who won."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from .court import (
    KITCHEN,
    NET_Y,
    depth_from_baseline,
    margin_inside,
    other,
    side_of,
)
from .events import Bounce, Hit
from .shots import BODY_HEIGHT, RuleClassifier, ShotClassifier, ShotFeatures, ShotType

RALLY_GAP_SECONDS = 4.0
SERVE_WAIT_SECONDS = 2.0
SERVE_ZONE = 1.2  # metres in front of the baseline a server may appear to stand
CLEARLY_OUT = 0.3
LINE_CALL = 0.15  # landings this close to a line are too close for one camera to judge


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass
class Shot:
    time: float
    track: int
    side: str
    type: ShotType
    volley: bool
    outcome: Outcome
    landing: tuple[float, float] | None = None


@dataclass
class Rally:
    start: float
    end: float
    shots: list[Shot]
    teams: dict[str, list[int]] = field(default_factory=dict)  # side -> player tracks
    review: list[str] = field(default_factory=list)  # why a person should check this rally

    @property
    def last(self) -> Shot:
        return self.shots[-1]

    @property
    def winner(self) -> str | None:
        """Side that won, or None if the ending wasn't seen."""
        if self.last.outcome is Outcome.UNKNOWN:
            return None
        return self.last.side if self.last.outcome is Outcome.PASS else other(self.last.side)


def build_rallies(
    events: list[Hit | Bounce], classifier: ShotClassifier | None = None
) -> list[Rally]:
    classifier = classifier or RuleClassifier()
    rallies = []
    for group in _split_on_gaps(events):
        while group:
            plays, group, serve_seen = _take_rally(group)
            if plays:
                rallies.append(_judge(plays, serve_seen, classifier))
                # Nobody serves this soon. It's someone knocking the dead ball back.
                group = [e for e in group if e.time > rallies[-1].end + SERVE_WAIT_SECONDS]
    return rallies


def _split_on_gaps(events):
    groups, last_hit = [], -np.inf
    for e in events:
        if isinstance(e, Hit):
            if e.time - last_hit > RALLY_GAP_SECONDS:
                groups.append([])
            last_hit = e.time
        if groups:
            groups[-1].append(e)
    return groups


def _take_rally(events):
    """Pull the first rally out of a run of events.

    Returns its plays as (hit, bounces before the next hit), the events left over, and whether
    it began with a visible serve.
    """
    hits = [i for i, e in enumerate(events) if isinstance(e, Hit)]
    serves = [
        i for i in hits if depth_from_baseline(events[i].position[1], events[i].side) <= SERVE_ZONE
    ]
    if serves:
        start, serve_seen = serves[0], True
    elif len(hits) >= 3:
        start, serve_seen = hits[0], False
    else:
        return [], [], False  # someone knocking the ball back between rallies

    plays: list[tuple[Hit, list[Bounce]]] = []
    i = start
    while i < len(events):
        e = events[i]
        if isinstance(e, Hit):
            if plays and _is_dead(*plays[-1]):
                break
            if len(plays) == 1 and e.track == plays[0][0].track:
                plays.clear()  # bouncing the ball on the paddle before serving
            plays.append((e, []))
        else:
            plays[-1][1].append(e)
        i += 1
    return plays, events[i:], serve_seen


def _is_dead(hit: Hit, bounces: list[Bounce]) -> bool:
    if not bounces:
        return False
    if len(bounces) >= 2:
        return True
    first = bounces[0]
    return _fell_short(hit, first) or margin_inside(first.position) < -CLEARLY_OUT


def _fell_short(hit: Hit, landing: Bounce) -> bool:
    return landing.off_net or side_of(landing.position[1]) == hit.side


def _judge(plays, serve_seen: bool, classifier: ShotClassifier) -> Rally:
    shots, review = [], []
    if not serve_seen:
        review.append("The serve wasn't seen")
    if any(hit.inferred for hit, _ in plays):
        review.append("One of the hits was hidden, so it was worked out from the ball's return")
    for n, (hit, bounces) in enumerate(plays):
        following = plays[n + 1][0] if n + 1 < len(plays) else None
        landing = bounces[0] if bounces else None
        if following:
            outcome = Outcome.PASS
        else:
            outcome, reason = _judge_last(hit, landing, is_serve=serve_seen and n == 0)
            if reason:
                review.append(reason)
        shots.append(
            Shot(
                time=hit.time,
                track=hit.track,
                side=hit.side,
                type=_name(n, hit, landing, following, serve_seen, classifier),
                volley=n > 0 and not plays[n - 1][1],
                outcome=outcome,
                landing=tuple(round(float(v), 2) for v in landing.position) if landing else None,
            )
        )
    last_hit, last_bounces = plays[-1]
    end = last_bounces[0].time if last_bounces else last_hit.time
    return Rally(start=plays[0][0].time, end=end, shots=shots, review=review)


def _judge_last(hit: Hit, landing: Bounce | None, is_serve: bool) -> tuple[Outcome, str | None]:
    if landing is None:
        return Outcome.UNKNOWN, "The ball was lost before it landed"
    if _fell_short(hit, landing):
        return Outcome.FAIL, None
    margin = margin_inside(landing.position)
    if is_serve:
        # A serve has to clear the kitchen, line included.
        margin = min(margin, abs(landing.position[1] - NET_Y) - KITCHEN)
    outcome = Outcome.PASS if margin >= 0 else Outcome.FAIL
    close = abs(margin) < LINE_CALL
    return outcome, "The last ball landed too close to a line to be sure" if close else None


def _name(n, hit, landing, following, serve_seen, classifier) -> ShotType:
    if serve_seen and n == 0:
        return ShotType.SERVE
    if serve_seen and n == 1:
        return ShotType.RETURN
    if landing:
        target, end, height = landing.position, landing.time, 0.0
    elif following:
        target, end = following.position, following.time
        height = following.contact_height * BODY_HEIGHT
    else:
        target, end, height = None, None, 0.0
    return classifier.classify(
        ShotFeatures(
            origin=hit.position,
            target=target,
            flight_time=end - hit.time if end else None,
            contact_height=hit.contact_height,
            end_height=height,
            bounced=landing is not None,
        )
    )
