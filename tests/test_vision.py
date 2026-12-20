from types import SimpleNamespace

import numpy as np
import pytest
import ultralytics
from ultralytics.engine.results import Boxes

from pickleball import cli
from pickleball.detections import BALL, PADDLE, PLAYER
from pickleball.vision import Detector

# What each pretend model reports in every frame: class, then confidence.
MODELS = {
    "ours.pt": ({0: "ball", 1: "player", 2: "paddle"}, [(0, 0.9), (1, 0.8), (2, 0.7)]),
    "stock.pt": (
        {0: "person", 2: "car", 32: "sports ball", 38: "tennis racket"},
        [(0, 0.6), (2, 0.9), (32, 0.5), (38, 0.4)],
    ),
    "cars.pt": ({0: "car"}, []),
}


class FakeYOLO:
    def __init__(self, weights):
        self.names, self.sees = MODELS[weights]

    def predict(self, frames, classes, conf, **_):
        rows = [(0, 0, 10, 20, p, c) for c, p in self.sees if c in classes and p >= conf]
        data = np.array(rows, dtype=float).reshape(-1, 6)
        boxes = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: Boxes(data, (720, 1280))))
        return [SimpleNamespace(boxes=boxes) for _ in frames]


@pytest.fixture(autouse=True)
def fake_yolo(monkeypatch):
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)


def seen(detector):
    frames = detector([np.zeros((720, 1280, 3), np.uint8)] * 2)
    assert len(frames) == 2
    return sorted((int(kind), float(conf)) for *_, conf, kind in frames[0])


def test_one_model_finds_everything():
    assert seen(Detector("stock.pt")) == sorted([(PLAYER, 0.6), (BALL, 0.5), (PADDLE, 0.4)])


def test_players_come_from_the_people_model_only():
    found = seen(Detector("ours.pt", "stock.pt"))
    assert found == sorted([(BALL, 0.9), (PADDLE, 0.7), (PLAYER, 0.6)])


def test_rejects_weights_that_cannot_see_players():
    with pytest.raises(ValueError, match="must detect players and balls"):
        Detector("cars.pt")


def test_stock_people_model_is_paired_with_trained_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.pick_weights(None) == (cli.STOCK_WEIGHTS, None)
    assert cli.pick_weights(cli.STOCK_WEIGHTS) == (cli.STOCK_WEIGHTS, None)
    assert cli.pick_weights("mine.pt") == ("mine.pt", cli.STOCK_WEIGHTS)
    trained = tmp_path / cli.DEFAULT_WEIGHTS
    trained.parent.mkdir()
    trained.touch()
    assert cli.pick_weights(None) == (cli.DEFAULT_WEIGHTS, cli.STOCK_WEIGHTS)
