"""Process finished sessions one at a time in the background."""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .analysis import build_report
from .court import Court
from .detections import Detections
from .store import Store

log = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        store: Store,
        weights: str | Path,
        people_weights: str | Path | None = None,
        device: str | None = None,
    ):
        self.store = store
        self.weights = weights
        self.people_weights = people_weights
        self.device = device
        self._detector = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        # Pick up anything a restart interrupted.
        for state in self.store.all():
            if state["status"] in ("queued", "processing"):
                self.submit(state["id"])
        self._thread.start()

    def submit(self, session_id: str) -> None:
        self.store.update(session_id, status="queued", progress=0.0, error=None)
        self._queue.put(session_id)

    def _run(self) -> None:
        while True:
            session_id = self._queue.get()
            try:
                self.store.update(session_id, status="processing")
                self.process(session_id)
                self.store.update(session_id, status="done", progress=1.0)
            except Exception as e:
                log.exception("Session %s failed", session_id)
                self.store.update(session_id, status="failed", error=str(e))

    @property
    def detector(self):
        if self._detector is None:
            from .vision import Detector

            self._detector = Detector(self.weights, self.people_weights, self.device)
        return self._detector

    def process(self, session_id: str) -> None:
        from .vision import register, watch

        state = self.store.get(session_id)
        folder = self.store.folder(session_id)
        videos = self.store.stitch(session_id)
        if not videos:
            raise ValueError("No video was uploaded")

        gallery = {}
        for player in state["players"]:
            try:
                gallery[player["name"]] = register(folder / player["clip"], self.detector)
            except ValueError as e:
                # Don't lose a session over one bad clip. Their tracks can be named by hand.
                log.warning("Can't recognise %s: %s", player["name"], e)
        if gallery:
            np.savez_compressed(folder / "gallery.npz", **gallery)

        started = last_saved = time.monotonic()

        def report_progress(seconds: float) -> None:
            nonlocal last_saved
            now = time.monotonic()
            if now - last_saved > 2:
                last_saved = now
                self.store.update(session_id, progress=round(seconds, 1))

        court = court_for(state, video_size(videos[0]))
        dets, looks, starts = watch(videos, self.detector, court, report_progress)
        log.info("Watched %.0f s of video in %.0f s", dets.times[-1], time.monotonic() - started)
        dets.save(folder / "detections.npz")
        self.store.save_looks(session_id, looks)
        self.store.update(
            session_id,
            videos=[{"file": v.name, "start": s} for v, s in zip(videos, starts, strict=True)],
        )
        rescore(self.store, session_id)


def video_size(path: Path) -> tuple[int, int]:
    video = cv2.VideoCapture(str(path))
    size = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()
    if not all(size):
        raise ValueError(f"Can't open {path.name}")
    return size


def court_for(state: dict, size: tuple[int, int]) -> Court:
    """Corners were tapped on a camera frame, which may not match the recording's size."""
    if not state["corners"]:
        raise ValueError("The court corners haven't been marked")
    scale = np.array(size) / state["frame_size"]
    return Court.from_corners(np.array(state["corners"], dtype=float) * scale)


def rally_clip(store: Store, session_id: str, rally: dict) -> Path:
    """Cut a short clip of one rally for the review screen. Clips are kept once made."""
    import imageio_ffmpeg

    folder = store.folder(session_id)
    clip = folder / "clips" / f"{rally['id']}.mp4"
    if clip.exists():
        return clip
    clip.parent.mkdir(exist_ok=True)
    start = max(rally["start"] - 1.5, 0)
    video = [v for v in store.get(session_id)["videos"] if v["start"] <= rally["start"]][-1]
    temp = clip.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-ss", f"{max(start - video['start'], 0):.2f}",
            "-i", str(folder / video["file"]),
            "-t", f"{rally['end'] - start + 2.5:.2f}",
            "-vf", "scale=1280:-2", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )  # fmt: skip
    os.replace(temp, clip)
    return clip


def rescore(store: Store, session_id: str) -> dict:
    """Rebuild the report from saved detections, using the latest names and rulings."""
    state = store.get(session_id)
    folder = store.folder(session_id)
    dets = Detections.load(folder / "detections.npz")
    gallery = {}
    if (folder / "gallery.npz").exists():
        with np.load(folder / "gallery.npz") as z:
            gallery = {name: z[name] for name in z.files}
    report = build_report(
        dets,
        court_for(state, dets.size),
        store.load_looks(session_id),
        gallery,
        {int(t): name for t, name in state["names"].items()},
        state["verdicts"],
    )
    store.save_report(session_id, report)
    return report
