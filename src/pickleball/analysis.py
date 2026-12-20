"""From saved detections to a session report. Takes seconds, so it reruns after every correction."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .ball import find_breaks, track_ball
from .court import FAR, NEAR, Court, side_of
from .detections import Detections
from .events import find_events, players_at
from .identity import Appearance, assign_names
from .rallies import Outcome, Rally, build_rallies
from .ranking import score_session

PLAYERS_PER_SIDE = 2
VOID = "void"


def find_rallies(dets: Detections, court: Court) -> list[Rally]:
    path = track_ball(dets)
    return build_rallies(find_events(find_breaks(path, dets.size), path, dets, court))


def set_teams(rally: Rally, names: dict[int, str], dets: Detections, court: Court) -> None:
    """Record who was on each side: the players seen there most, hitters first."""
    seen = {NEAR: Counter(), FAR: Counter()}
    frames = np.searchsorted(dets.times, np.arange(rally.start, rally.end + 0.25, 0.25))
    for f in frames[frames < len(dets.times)]:
        for track, _, position in players_at(dets, court, int(f)):
            seen[side_of(position[1])][track] += 1
    for shot in rally.shots:
        seen[shot.side][shot.track] += len(frames)
    rally.teams = {}
    for side, counts in seen.items():
        members: dict[str, list[int]] = {}
        for track, _ in counts.most_common():
            who = names.get(track, f"#{track}")
            if who in members or len(members) < PLAYERS_PER_SIDE:
                members.setdefault(who, []).append(track)
        rally.teams[side] = [t for tracks in members.values() for t in tracks]


def rally_id(rally: Rally) -> str:
    return f"{rally.start:.1f}"


def build_report(
    dets: Detections,
    court: Court,
    looks: dict[int, Appearance],
    gallery: dict[str, np.ndarray],
    fixed_names: dict[int, str] | None = None,
    verdicts: dict[str, str] | None = None,
) -> dict:
    """`verdicts` holds a person's ruling on how a rally's last shot ended: pass, fail or void."""
    names = assign_names(looks, gallery, dets.seen_together(), fixed_names)
    rallies = find_rallies(dets, court)
    for rally in rallies:
        ruling = (verdicts or {}).get(rally_id(rally))
        if ruling:
            rally.last.outcome = Outcome.UNKNOWN if ruling == VOID else Outcome(ruling)
            rally.review = []
        set_teams(rally, names, dets, court)
        unnamed = {s.track for s in rally.shots} - names.keys()
        if unnamed:
            rally.review.append("A player in this rally has no name")
    players = score_session(rallies, names)
    return {
        "players": [
            {
                "name": p.name,
                "score": round(p.score, 3),
                "credit": p.credit,
                "rallies": p.rallies,
                "won": p.won,
                "winners": p.winners,
                "errors": p.errors,
                "shots": {
                    kind: {"passed": passed, "total": total}
                    for kind, (passed, total) in sorted(p.shots.items())
                },
            }
            for p in sorted(players.values(), key=lambda p: -p.score)
        ],
        "rallies": [_describe(r, names) for r in rallies],
        "tracks": [
            {
                "id": track,
                "name": names.get(track),
                "first": round(look.first, 1),
                "last": round(look.last, 1),
            }
            for track, look in sorted(looks.items(), key=lambda kv: -kv[1].count)
        ],
    }


def _describe(rally: Rally, names: dict[int, str]) -> dict:
    def who(track):
        return names.get(track, f"#{track}")

    return {
        "id": rally_id(rally),
        "start": round(rally.start, 2),
        "end": round(rally.end, 2),
        "winner": sorted({who(t) for t in rally.teams.get(rally.winner, [])}),
        "decided_by": who(rally.last.track),
        "ending": rally.last.outcome.value,
        "review": rally.review,
        "shots": [
            {
                "time": round(s.time, 2),
                "player": who(s.track),
                "type": s.type.value,
                "volley": s.volley,
                "outcome": s.outcome.value,
                "landing": s.landing,
            }
            for s in rally.shots
        ],
    }
