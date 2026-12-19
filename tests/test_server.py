"""The whole web flow, with the vision models swapped for simulated detections."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pickleball import vision
from pickleball.detections import PLAYER
from pickleball.identity import Appearance, embed
from pickleball.server import create_app
from pickleball.simulate import Camera, Simulator
from pickleball.store import NotFound, Store
from pickleball.worker import Worker

NAMES = {1: "Ana", 2: "Ben", 3: "Cam", 4: "Dee"}
COLOURS = {"Ana": (30, 30, 200), "Ben": (200, 40, 30), "Cam": (30, 180, 40), "Dee": (30, 200, 220)}
WEBM = {"Content-Type": "video/webm"}


def picture(name):
    return np.full((160, 60, 3), COLOURS[name], np.uint8)


@pytest.fixture(scope="module")
def play():
    camera = Camera(position=(3.048, -8.0, 3.5), look_at=(3.048, 5, 0.6), focal=1500)
    sim = Simulator(200, camera=camera)
    dets, _ = sim.session(rallies=6)
    looks = {}
    for track, name in NAMES.items():
        looks[track] = Appearance()
        mine = dets.times[dets.frame[(dets.kind == PLAYER) & (dets.track == track)]]
        for t in (mine[0], mine[-1]):
            looks[track].add(picture(name), t)
    return sim, dets, looks


@pytest.fixture
def client(tmp_path, play, monkeypatch):
    _, dets, looks = play
    monkeypatch.setattr(vision, "watch", lambda videos, *a: (dets, looks, [0.0]))
    monkeypatch.setattr(
        vision, "register", lambda clip, _: np.stack([embed(picture(clip.read_text()))])
    )
    monkeypatch.setattr("pickleball.worker.video_size", lambda _: (1920, 1080))
    monkeypatch.setattr(Worker, "detector", None)
    store = Store(tmp_path)
    with TestClient(create_app(store, Worker(store, "unused.pt"))) as c:
        c.store = store
        yield c


def set_up(client, sim):
    sid = client.post("/api/sessions").json()["id"]
    for name in NAMES.values():
        r = client.post(
            f"/api/sessions/{sid}/players",
            data={"name": name, "consent": "yes"},
            files={"clip": ("spin", name.encode(), "video/webm")},
        )
        assert r.status_code == 201
    corners = [list(map(float, c)) for c in sim.camera.corners()]
    r = client.put(
        f"/api/sessions/{sid}/court", json={"corners": corners, "width": 1920, "height": 1080}
    )
    assert r.status_code == 200
    return sid


def wait(client, sid):
    for _ in range(200):
        state = client.get(f"/api/sessions/{sid}").json()
        if state["status"] in ("done", "failed"):
            assert state["status"] == "done", state["error"]
            return state["report"]
        time.sleep(0.05)
    raise AssertionError("Processing never finished")


def test_record_process_and_correct_a_session(client, play):
    sid = set_up(client, play[0])
    url = f"/api/sessions/{sid}"
    # Out of order and repeated, as retries can be.
    for index, data in [(1, b"two"), (0, b"one"), (1, b"two")]:
        assert client.put(f"{url}/parts/0/chunks/{index}", content=data, headers=WEBM).is_success

    r = client.post(f"{url}/finish", json={"chunks": [3]})
    assert r.status_code == 409
    assert r.json()["detail"]["missing"] == [[0, 2]]

    client.put(f"{url}/parts/0/chunks/2", content=b"three", headers=WEBM)
    assert client.post(f"{url}/finish", json={"chunks": [3]}).status_code == 202
    report = wait(client, sid)
    assert (client.store.folder(sid) / "video-000.webm").read_bytes() == b"onetwothree"
    assert {t["id"]: t["name"] for t in report["tracks"]} == NAMES
    assert {p["name"] for p in report["players"]} == set(NAMES.values())

    board = client.get("/api/leaderboard").json()
    assert [r["rank"] for r in board] == [1, 2, 3, 4]

    renamed = client.put(f"{url}/tracks/1", json={"name": "Eve"}).json()
    assert "Eve" in {p["name"] for p in renamed["players"]}

    rally = renamed["rallies"][0]["id"]
    ruled = client.put(f"{url}/rallies/{rally}", json={"ending": "void"}).json()
    assert ruled["rallies"][0]["winner"] == []
    assert sum(p["won"] for p in ruled["players"]) == sum(p["won"] for p in renamed["players"]) - 2

    assert client.get(f"{url}/tracks/1.jpg").headers["content-type"] == "image/jpeg"


def test_players_must_consent(client):
    sid = client.post("/api/sessions").json()["id"]
    r = client.post(
        f"/api/sessions/{sid}/players",
        data={"name": "Ana"},
        files={"clip": ("spin", b"x", "video/webm")},
    )
    assert r.status_code == 422


def test_bad_requests(client):
    sid = client.post("/api/sessions").json()["id"]
    url = f"/api/sessions/{sid}"
    assert client.get("/api/sessions/0123456789abcdef").status_code == 404
    assert client.get("/api/sessions/not-an-id").status_code == 404
    with pytest.raises(NotFound):
        client.store.folder("..")
    assert client.put(f"{url}/parts/0/chunks/0", content=b"x").status_code == 415
    assert client.put(f"{url}/parts/0/chunks/0", content=b"", headers=WEBM).status_code == 400
    assert client.post(f"{url}/finish", json={"chunks": [0]}).status_code == 409
    crossed = {"corners": [[0, 9], [9, 0], [9, 9], [0, 0]], "width": 9, "height": 9}
    assert client.put(f"{url}/court", json=crossed).status_code == 422


@pytest.mark.parametrize(
    "kind", ["video/webm;codecs=vp9", "video/mp4", "video/x-matroska;codecs=avc1"]
)
def test_accepts_what_phones_record(client, kind):
    sid = client.post("/api/sessions").json()["id"]
    r = client.put(
        f"/api/sessions/{sid}/parts/0/chunks/0", content=b"x", headers={"Content-Type": kind}
    )
    assert r.json() == {"received": 1}


def test_serves_the_page(client):
    assert "Pickleball ranker" in client.get("/").text


def test_reads_video_frames_with_rising_times(tmp_path):
    path = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for i in range(30):
        out.write(np.full((180, 320, 3), i * 8, np.uint8))
    out.release()
    times = [t for t, _ in vision.read_video(path)]
    assert len(times) == 30
    assert np.allclose(np.diff(times), 1 / 30, atol=0.01)
