import numpy as np
import pytest

from pickleball.court import KITCHEN, LENGTH, NET_Y, WIDTH, Court, in_kitchen, margin_inside
from pickleball.simulate import Camera


@pytest.fixture
def camera():
    return Camera()


@pytest.fixture
def court(camera):
    return Court.from_corners(camera.corners())


@pytest.mark.parametrize("spot", [(0, 0), (3, 2), (WIDTH, NET_Y), (1, 12.9), (-0.8, 15)])
def test_locates_ground_points(camera, court, spot):
    pixel, _ = camera.project((*spot, 0))
    assert court.locate(pixel) == pytest.approx(spot, abs=0.01)


def test_sky_has_no_ground_position(court):
    assert np.isnan(court.locate((960, -900))).all()


def test_depth_from_apparent_size(camera, court):
    _, distance = camera.project((WIDTH / 2, 9, 0))
    assert court.depth_from_size(camera.focal * 0.074 / distance, 0.074) == pytest.approx(
        9, abs=0.2
    )


@pytest.mark.parametrize(
    "order, message",
    [((1, 0, 3, 2), "swapped"), ((3, 2, 1, 0), "lower"), ((0, 2, 1, 3), "cross")],
)
def test_rejects_corners_in_the_wrong_order(camera, order, message):
    corners = camera.corners()
    with pytest.raises(ValueError, match=message):
        Court.from_corners([corners[i] for i in order])


def test_lines_count_as_in():
    assert margin_inside((0, 0)) == 0
    assert margin_inside((-0.2, 5)) == pytest.approx(-0.2)
    assert in_kitchen((3, NET_Y + KITCHEN - 0.01))
    assert not in_kitchen((3, LENGTH - 1))
