"""Rally rules on hand-written events. The camera side is tested in test_simulated_play.py."""

import numpy as np
import pytest

from pickleball.court import FAR, LENGTH, NEAR, NET_Y
from pickleball.events import Bounce, Hit
from pickleball.rallies import Outcome, build_rallies
from pickleball.shots import ShotType

SERVER, PARTNER, RECEIVER, OTHER = 1, 2, 3, 4


def hit(t, track, y, height=0.5, **kw):
    side = NEAR if y < NET_Y else FAR
    return Hit(t, int(t * 60), track, side, np.zeros(2), np.array([3.0, y]), height, **kw)


def bounce(t, y, x=3.0, **kw):
    return Bounce(t, int(t * 60), np.array([x, y]), **kw)


SERVE = [hit(0, SERVER, -0.2), bounce(1.0, 11)]
RETURN = [hit(1.5, RECEIVER, 13), bounce(2.7, 2)]


def only(events):
    rallies = build_rallies(events)
    assert len(rallies) == 1
    return rallies[0]


def test_unreturned_shot_wins():
    r = only([*SERVE, *RETURN, bounce(3.4, -1)])
    assert (r.winner, r.last.track, r.last.outcome) == (FAR, RECEIVER, Outcome.PASS)
    assert [s.type for s in r.shots] == [ShotType.SERVE, ShotType.RETURN]


def test_ball_out_loses_even_if_someone_then_plays_it():
    r = only([*SERVE, hit(1.5, RECEIVER, 13), bounce(2.7, -1.2), hit(3.2, SERVER, -2)])
    assert (r.winner, r.last.track, r.last.outcome) == (NEAR, RECEIVER, Outcome.FAIL)


def test_ball_into_net_loses():
    r = only([*SERVE, hit(1.5, RECEIVER, 13), bounce(2.2, NET_Y - 0.1, off_net=True)])
    assert (r.winner, r.last.outcome) == (NEAR, Outcome.FAIL)


@pytest.mark.parametrize("y, winner", [(NET_Y + 1.5, FAR), (NET_Y + 2.6, NEAR)])
def test_serve_must_clear_the_kitchen(y, winner):
    assert only([hit(0, SERVER, -0.2), bounce(1.0, y)]).winner == winner


def test_unseen_ending_has_no_winner_and_asks_for_review():
    r = only([*SERVE, hit(1.5, RECEIVER, 13)])
    assert r.winner is None
    assert r.review


@pytest.mark.parametrize("y, flagged", [(0.05, True), (2, False)])
def test_close_calls_ask_for_review(y, flagged):
    r = only([*SERVE, hit(1.5, RECEIVER, 13), bounce(2.7, y)])
    assert bool(r.review) == flagged


def test_guessed_hits_ask_for_review():
    r = only([*SERVE, hit(1.5, RECEIVER, 13, inferred=True), bounce(2.7, 2)])
    assert r.review


def test_volley_is_a_hit_before_the_bounce():
    r = only([*SERVE, *RETURN, hit(3.2, PARTNER, 1), hit(3.8, OTHER, 9), bounce(4.5, 3)])
    assert [s.volley for s in r.shots] == [False, False, False, True]


def test_knocking_the_ball_back_between_rallies_is_ignored():
    assert build_rallies([hit(0, SERVER, 5), bounce(0.8, 9)]) == []


def test_long_pause_starts_a_new_rally():
    later = [hit(20, RECEIVER, LENGTH + 0.2), bounce(21, 2)]
    assert len(build_rallies([*SERVE, *RETURN, *later])) == 2


@pytest.mark.parametrize(
    "y, height, land, flight, expected",
    [
        (4, 0.5, NET_Y + 1, 0.8, ShotType.DINK),
        (0.5, 0.5, NET_Y + 1.2, 1.1, ShotType.DROP),
        (0.5, 0.5, 12, 0.8, ShotType.DRIVE),
        (4, 1.2, 12, 0.5, ShotType.SMASH),
        (2, 0.5, 12.5, 1.9, ShotType.LOB),
    ],
)
def test_shot_types(y, height, land, flight, expected):
    r = only([*SERVE, *RETURN, hit(3.2, SERVER, y, height), bounce(3.2 + flight, land)])
    assert r.last.type == expected
