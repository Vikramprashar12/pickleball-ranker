"""Turn judged rallies into credit, session scores and a leaderboard."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .court import other
from .rallies import Outcome, Rally

# Starting weights from the design doc, to tune once real sessions come in.
TEAM_WIN = 1.0
WINNING_SHOT = 1.0
LOSING_ERROR = -1.0

SESSIONS_AVERAGED = 5


@dataclass
class PlayerSession:
    name: str
    credit: float = 0.0
    rallies: int = 0
    won: int = 0
    winners: int = 0
    errors: int = 0
    shots: dict[str, list[int]] = field(default_factory=dict)  # type -> [passed, judged]

    @property
    def score(self) -> float:
        """Credit per rally, so long and short sessions compare fairly."""
        return self.credit / self.rallies if self.rallies else 0.0


def score_session(rallies: list[Rally], names: dict[int, str]) -> dict[str, PlayerSession]:
    """Credit every player. Rallies whose winner is unknown don't count for or against anyone.

    `names` maps player tracks to names. Unnamed tracks are skipped.
    """
    players: dict[str, PlayerSession] = {}

    def player(track: int) -> PlayerSession | None:
        name = names.get(track)
        return players.setdefault(name, PlayerSession(name)) if name else None

    for rally in rallies:
        for shot in rally.shots:
            p = player(shot.track)
            if p and shot.outcome is not Outcome.UNKNOWN:
                tally = p.shots.setdefault(shot.type.value, [0, 0])
                tally[0] += shot.outcome is Outcome.PASS
                tally[1] += 1
        if rally.winner is None:
            continue
        for side, won in ((rally.winner, True), (other(rally.winner), False)):
            for name in {names[t] for t in rally.teams.get(side, []) if t in names}:
                p = players.setdefault(name, PlayerSession(name))
                p.rallies += 1
                p.won += won
                p.credit += TEAM_WIN if won else 0.0
        hitter = player(rally.last.track)
        if hitter is None:
            continue
        if rally.last.outcome is Outcome.PASS:
            hitter.winners += 1
            hitter.credit += WINNING_SHOT
        else:
            hitter.errors += 1
            hitter.credit += LOSING_ERROR
    return players


def leaderboard(session_scores: list[dict[str, float]]) -> list[dict]:
    """Rank by the average of each player's latest sessions. Sessions come oldest first."""
    history = defaultdict(list)
    for scores in session_scores:
        for name, score in scores.items():
            history[name].append(score)
    rows = [
        {
            "name": name,
            "rating": round(sum(recent) / len(recent), 3),
            "sessions": len(scores),
        }
        for name, scores in history.items()
        for recent in [scores[-SESSIONS_AVERAGED:]]
    ]
    rows.sort(key=lambda r: (-r["rating"], r["name"].lower()))
    for place, row in enumerate(rows, 1):
        row["rank"] = place
    return rows
