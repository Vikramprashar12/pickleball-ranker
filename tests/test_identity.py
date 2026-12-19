import numpy as np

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


def test_names_tracks_by_clothing():
    tracks = {1: look("Ben", 0, 10), 2: look("Ana", 0, 10), 3: look("Ana", 12, 20)}
    assert assign_names(tracks, GALLERY) == {1: "Ben", 2: "Ana", 3: "Ana"}


def test_nobody_is_in_two_places_at_once():
    names = assign_names({1: look("Ana", 0, 10), 2: look("Ana", 5, 15)}, GALLERY)
    assert list(names.values()).count("Ana") == 1


def test_names_set_by_hand_win():
    tracks = {1: look("Ana", 0, 10), 2: look("Ana", 0, 10)}
    names = assign_names(tracks, GALLERY, fixed={2: "Ana"})
    assert names[2] == "Ana"
    assert names.get(1) != "Ana"
