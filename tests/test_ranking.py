import pytest

from pickleball.court import FAR, NEAR
from pickleball.rallies import Outcome, Rally, Shot
from pickleball.ranking import leaderboard, score_session
from pickleball.shots import ShotType

NAMES = {1: "Ana", 2: "Ben", 3: "Cam", 4: "Dee"}
TEAMS = {NEAR: [1, 2], FAR: [3, 4]}


def rally(track, side, outcome, teams=TEAMS):
    return Rally(0, 1, [Shot(0, track, side, ShotType.DRIVE, False, outcome)], teams)


def credits(*rallies):
    return {n: p.credit for n, p in score_session(list(rallies), NAMES).items()}


def test_winner_earns_extra_on_top_of_the_team():
    assert credits(rally(1, NEAR, Outcome.PASS)) == {"Ana": 2, "Ben": 1, "Cam": 0, "Dee": 0}


def test_error_costs_the_player_who_made_it_not_the_partner():
    assert credits(rally(1, NEAR, Outcome.FAIL)) == {"Ana": -1, "Ben": 0, "Cam": 1, "Dee": 1}


def test_unknown_endings_count_for_nobody():
    players = score_session([rally(1, NEAR, Outcome.UNKNOWN)], NAMES)
    assert all(p.rallies == 0 and p.credit == 0 for p in players.values())


def test_a_player_split_over_two_tracks_is_counted_once():
    teams = {NEAR: [1, 9, 2], FAR: [3, 4]}
    players = score_session([rally(1, NEAR, Outcome.PASS, teams)], NAMES | {9: "Ana"})
    assert (players["Ana"].rallies, players["Ana"].credit) == (1, 2)


def test_score_is_per_rally_and_pass_rate_is_per_type():
    ana = score_session([rally(1, NEAR, Outcome.PASS), rally(1, NEAR, Outcome.FAIL)], NAMES)["Ana"]
    assert ana.score == pytest.approx(0.5)
    assert ana.shots == {"drive": [1, 2]}


def test_leaderboard_uses_only_the_last_five_sessions():
    board = leaderboard([{"Ana": 9.0}] + [{"Ana": 1.0, "Ben": 1.5}] * 5)
    assert [(r["rank"], r["name"], r["rating"], r["sessions"]) for r in board] == [
        (1, "Ben", 1.5, 5),
        (2, "Ana", 1.0, 6),
    ]
