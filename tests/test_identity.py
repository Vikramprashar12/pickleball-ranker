import numpy as np

from pickleball.detections import BALL, PLAYER, Detections
from pickleball.identity import Appearance, assign_names, embed

RNG = np.random.default_rng(0)
OUTFITS = {"Ana": ((40, 40, 200), (30, 30, 30)), "Ben": ((200, 60, 40), (220, 220, 220))}


def picture(name):
    """A crude player on a grey court: shirt on top, shorts below. Colours are BGR."""
    shirt, shorts = OUTFITS[name]
    img = np.full((180, 70, 3), 120, np.uint8)
    img[30:95, 15:55] = shirt
    img[95:170, 15:55] = shorts
    return np.clip(img + RNG.normal(0, 12, img.shape), 0, 255).astype(np.uint8)


def look(name, start, end):
    a = Appearance()
    for t in np.linspace(start, end, 6):
        a.add(picture(name), t)
    return a


GALLERY = {n: np.stack([embed(picture(n)) for _ in range(4)]) for n in OUTFITS}


def test_dark_clothes_are_not_mistaken_for_bright_ones():
    """Near-black cloth has a hue too, but it's mostly noise."""

    def shirt(bgr):
        img = np.full((180, 70, 3), bgr, np.uint8)
        return embed(np.clip(img + RNG.normal(0, 6, img.shape), 0, 255).astype(np.uint8))

    navy, black, blue = shirt((45, 28, 22)), shirt((30, 30, 30)), shirt((210, 110, 50))
    assert navy @ black > navy @ blue + 0.2


def test_names_tracks_by_clothing():
    tracks = {1: look("Ben", 0, 10), 2: look("Ana", 0, 10), 3: look("Ana", 12, 20)}
    assert assign_names(tracks, GALLERY, {frozenset((1, 2))}) == {1: "Ben", 2: "Ana", 3: "Ana"}


def test_one_odd_registration_picture_does_not_decide_a_name():
    """For example, a frame where someone in another outfit walked past."""
    gallery = {
        "Ana": GALLERY["Ana"],
        "Ben": np.stack([*GALLERY["Ben"], look("Ana", 0, 10).mean]),
    }
    assert assign_names({1: look("Ana", 0, 10)}, gallery, set()) == {1: "Ana"}


def test_nobody_is_in_two_places_at_once():
    tracks = {1: look("Ana", 0, 10), 2: look("Ana", 5, 15)}
    names = assign_names(tracks, GALLERY, {frozenset((1, 2))})
    assert list(names.values()).count("Ana") == 1


def test_a_player_lost_and_found_again_keeps_their_name():
    """Their tracks can overlap in time without both being in view at any moment."""
    tracks = {1: look("Ana", 0, 10), 2: look("Ana", 4, 6)}
    assert assign_names(tracks, GALLERY, set()) == {1: "Ana", 2: "Ana"}


def test_seen_together_needs_more_than_a_moment():
    """A player can briefly be detected twice, which doesn't make them two people."""
    box = (0, 0, 10, 20, 0.9)
    rows = [(f, PLAYER, 1, *box) for f in range(60)]
    rows += [(f, PLAYER, 2, *box) for f in range(10, 40)]
    rows += [(f, PLAYER, 3, *box) for f in range(50, 55)]
    rows += [(f, BALL, -1, *box) for f in range(60)]
    dets = Detections.from_rows(np.arange(60) / 30, (1920, 1080), rows)
    assert dets.seen_together() == {frozenset((1, 2))}


def test_names_set_by_hand_win():
    tracks = {1: look("Ana", 0, 10), 2: look("Ana", 0, 10)}
    names = assign_names(tracks, GALLERY, {frozenset((1, 2))}, fixed={2: "Ana"})
    assert names[2] == "Ana"
    assert names.get(1) != "Ana"
