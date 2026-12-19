"""Score the whole analysis against simulated rallies, where the right answers are known.

The limits sit a little under what it scores today, so a drop in quality fails the build.
"""

import pytest

from pickleball.analysis import find_rallies
from pickleball.simulate import Camera, Simulator

GOOD_VIEW = dict(position=(3.048, -8.0, 3.5), look_at=(3.048, 5, 0.6), focal=1500)


@pytest.mark.parametrize("seed", [200, 201, 202, 203])
def test_finds_rallies_and_winners(seed):
    sim = Simulator(seed, camera=Camera(**GOOD_VIEW))
    dets, truth = sim.session(rallies=12)
    found = find_rallies(dets, sim.court)

    right_winner = right_player = 0
    for true in truth:
        match = [r for r in found if abs(r.start - true.shots[0].time) < 0.3]
        if match and match[0].winner == true.winner:
            right_winner += 1
            right_player += match[0].last.track == true.shots[-1].track
    assert right_winner >= 8
    assert right_player >= 7
    assert abs(len(found) - len(truth)) <= 3
