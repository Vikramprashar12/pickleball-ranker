"""Everything the vision models saw in a session, in a compact form that can be saved.

Detection is the slow step. Saving its output means fixing a name or a court corner later only
re-runs the analysis, which takes seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BALL, PLAYER, PADDLE = 0, 1, 2


@dataclass
class Detections:
    times: np.ndarray  # (F,) seconds since the session started
    size: tuple[int, int]  # frame width, height
    frame: np.ndarray  # (N,) sorted frame index of each detection
    kind: np.ndarray  # (N,) BALL, PLAYER or PADDLE
    track: np.ndarray  # (N,) player track id, -1 for everything else
    box: np.ndarray  # (N, 4) x1, y1, x2, y2 in pixels
    conf: np.ndarray  # (N,)

    def __post_init__(self):
        order = np.argsort(self.frame, kind="stable")
        for name in ("frame", "kind", "track", "box", "conf"):
            setattr(self, name, np.asarray(getattr(self, name))[order])
        self._starts = np.searchsorted(self.frame, np.arange(len(self.times) + 1))

    @classmethod
    def from_rows(cls, times, size, rows) -> Detections:
        """Rows are (frame, kind, track, x1, y1, x2, y2, conf)."""
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
        return cls(
            times=np.asarray(times, dtype=np.float64),
            size=(int(size[0]), int(size[1])),
            frame=a[:, 0].astype(np.int64),
            kind=a[:, 1].astype(np.int8),
            track=a[:, 2].astype(np.int64),
            box=a[:, 3:7].astype(np.float32),
            conf=a[:, 7].astype(np.float32),
        )

    def at(self, frame: int, kind: int) -> np.ndarray:
        """Indices of one kind of detection in one frame."""
        lo, hi = self._starts[frame], self._starts[frame + 1]
        return lo + np.flatnonzero(self.kind[lo:hi] == kind)

    def seen_together(self, seconds: float = 0.5) -> set[frozenset[int]]:
        """Pairs of player tracks in view at the same moment for at least this long in total."""
        players = self.kind == PLAYER
        frame, track = self.frame[players], self.track[players]
        pairs = []
        # Players in one frame sit next to each other, so compare each with the 1st, 2nd... after.
        for step in range(1, len(frame)):
            same = frame[step:] == frame[:-step]
            if not same.any():
                break
            pairs.append(np.column_stack([track[:-step][same], track[step:][same]]))
        if not pairs:
            return set()
        found, count = np.unique(np.sort(np.concatenate(pairs)), axis=0, return_counts=True)
        enough = count * np.median(np.diff(self.times)) >= seconds
        return {frozenset(pair) for pair in found[enough].tolist()}

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            times=self.times,
            size=np.array(self.size),
            frame=self.frame,
            kind=self.kind,
            track=self.track,
            box=self.box,
            conf=self.conf,
        )

    @classmethod
    def load(cls, path: Path) -> Detections:
        with np.load(path) as z:
            return cls(
                times=z["times"],
                size=(int(z["size"][0]), int(z["size"][1])),
                frame=z["frame"],
                kind=z["kind"],
                track=z["track"],
                box=z["box"],
                conf=z["conf"],
            )


def feet(box) -> np.ndarray:
    """The ground contact point of a player box: middle of its bottom edge."""
    return np.array([(box[0] + box[2]) / 2, box[3]])
