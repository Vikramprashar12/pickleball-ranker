"""Run the detector over video: find players, paddles and the ball, and follow the players."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .court import Court, on_or_near_court
from .detections import BALL, PADDLE, PLAYER, Detections, feet
from .identity import Appearance, embed

# Names used by our dataset and by COCO, so a stock model works until ours is trained.
KINDS = {
    "ball": BALL,
    "sports ball": BALL,
    "player": PLAYER,
    "person": PLAYER,
    "paddle": PADDLE,
    "tennis racket": PADDLE,
}
MIN_CONF = {BALL: 0.15, PLAYER: 0.1, PADDLE: 0.25}
LOOK_EVERY = 0.5  # seconds between appearance samples of each track
CHUNK = 8


class Detector:
    def __init__(self, weights: str | Path, image_size: int = 1280, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.image_size = image_size
        self.device = device
        self.kinds = {i: KINDS[n] for i, n in self.model.names.items() if n in KINDS}
        if PLAYER not in self.kinds.values() or BALL not in self.kinds.values():
            raise ValueError(f"{weights} must detect players and balls, not {self.model.names}")

    def __call__(self, frames: list[np.ndarray]):
        return self.model.predict(
            frames,
            imgsz=self.image_size,
            conf=min(MIN_CONF.values()),
            classes=list(self.kinds),
            device=self.device,
            quantize=16,  # half precision on a GPU: about 45% faster. Ignored on a CPU
            verbose=False,
        )


def read_video(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    """Frames with their own timestamps. Phones record at an uneven rate, so counting frames
    would drift."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Can't open {path.name}")
    previous = -1.0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                return
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= previous:
                t = previous + 1 / 120
            previous = t
            yield t, frame
    finally:
        video.release()


def _chunks(frames, n):
    chunk = []
    for item in frames:
        chunk.append(item)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def watch(
    videos: list[Path],
    detector: Detector,
    court: Court,
    on_progress: Callable[[float], None] = lambda seconds: None,
) -> tuple[Detections, dict[int, Appearance], list[float]]:
    """Detect and track everything in a session. This is the slow, one-off step.

    Also returns when each video starts on the session clock.
    """
    from ultralytics.trackers.byte_tracker import BYTETracker

    times, rows, size = [], [], None
    looks: dict[int, Appearance] = defaultdict(Appearance)
    next_look: dict[int, float] = defaultdict(float)
    offset = 0.0
    starts = []
    track_base = 0
    for video in videos:
        starts.append(offset)
        tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=0.35,
                track_low_thresh=0.1,
                new_track_thresh=0.4,
                track_buffer=90,
                match_thresh=0.8,
                fuse_score=True,
            )
        )
        highest = track_base
        t = 0.0
        for chunk in _chunks(read_video(video), CHUNK):
            for (t, image), result in zip(chunk, detector([c[1] for c in chunk]), strict=True):
                frame = len(times)
                times.append(offset + t)
                size = size or (image.shape[1], image.shape[0])
                boxes = result.boxes.cpu().numpy()
                kind = np.array([detector.kinds[int(c)] for c in boxes.cls], dtype=int)
                for i in np.flatnonzero((kind == BALL) | (kind == PADDLE)):
                    if boxes.conf[i] >= MIN_CONF[kind[i]]:
                        rows.append((frame, kind[i], -1, *boxes.xyxy[i], boxes.conf[i]))
                for x1, y1, x2, y2, track, conf, *_ in tracker.update(boxes[kind == PLAYER], image):
                    box = np.array([x1, y1, x2, y2])
                    spot = court.locate(feet(box))
                    if not np.isfinite(spot).all() or not on_or_near_court(spot):
                        continue  # someone on the next court
                    track = track_base + int(track)
                    highest = max(highest, track)
                    rows.append((frame, PLAYER, track, *box, conf))
                    if offset + t >= next_look[track]:
                        next_look[track] = offset + t + LOOK_EVERY
                        crop = _crop(image, box)
                        if crop is not None:
                            looks[track].add(crop, offset + t)
            on_progress(offset + t)
        # A gap between recordings must not look like continuous play.
        offset += t + 10.0
        track_base = highest
    if not times:
        raise ValueError("The recording has no readable video")
    return Detections.from_rows(times, size, rows), dict(looks), starts


def register(video: Path, detector: Detector, views: int = 12) -> np.ndarray:
    """Signatures of one player from several angles of their registration spin."""
    frames = [f for _, f in read_video(video)]
    if not frames:
        raise ValueError("The registration clip has no readable video")
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, views).astype(int)]
    found = []
    for chunk in _chunks(picks, CHUNK):
        for image, result in zip(chunk, detector(chunk), strict=True):
            boxes = result.boxes.cpu().numpy()
            people = [
                b
                for b, c, p in zip(boxes.xyxy, boxes.cls, boxes.conf, strict=True)
                if detector.kinds[int(c)] == PLAYER and p > 0.4
            ]
            if people:
                # The person registering stands closest, so they fill the most of the frame.
                crop = _crop(image, max(people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
                if crop is not None:
                    found.append(embed(crop))
    if len(found) < 3:
        raise ValueError("Couldn't see the player clearly enough. Record the spin again")
    return np.stack(found)


def _crop(image, box):
    x1, y1 = np.maximum(box[:2], 0).astype(int)
    x2, y2 = box[2:].astype(int)
    crop = image[y1:y2, x1:x2]
    return crop if crop.shape[0] >= 24 and crop.shape[1] >= 10 else None
