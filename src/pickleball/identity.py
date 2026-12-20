"""Match player tracks to the names given at registration, by clothing.

Faces are only a few pixels wide from the baseline, so this compares colours instead. Each body
box is cut into bands from shoulders to shoes, and each band becomes a colour histogram. Two
players in matching outfits will look alike, which is what the review screen is for.

`embed` can be swapped for a re-identification network such as OSNet without touching the rest.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

BANDS = 4
MIN_SIMILARITY = 0.6


def embed(crop: np.ndarray) -> np.ndarray:
    """Colour signature of a BGR crop of one player, as a unit vector."""
    h, w = crop.shape[:2]
    # The middle of the box is mostly the player. The edges are mostly court.
    body = cv2.resize(crop[int(0.12 * h) : h, int(0.25 * w) : max(int(0.75 * w), 1)], (32, 96))
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    parts = []
    for band in np.array_split(hsv, BANDS):
        hue, sat, val = (band[..., i].ravel().astype(np.float32) for i in range(3))
        # Hue means little for grey, black or very dark clothes, so weight it by how vivid it is.
        vivid = sat * val / 255**2
        colour, _ = np.histogram(hue, bins=12, range=(0, 180), weights=vivid)
        shade, _ = np.histogram(val, bins=6, range=(0, 256), weights=1 - vivid)
        parts.append(np.concatenate([colour, shade]))
    v = np.sqrt(np.concatenate(parts))
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


@dataclass
class Appearance:
    """Running average look of one track, plus its clearest picture for the review screen."""

    total: np.ndarray | None = None
    count: int = 0
    first: float = np.inf
    last: float = -np.inf
    thumbnail: np.ndarray | None = field(default=None, repr=False)
    _thumb_area: int = 0

    def add(self, crop: np.ndarray, time: float) -> None:
        v = embed(crop)
        self.total = v if self.total is None else self.total + v
        self.count += 1
        self.first, self.last = min(self.first, time), max(self.last, time)
        area = crop.shape[0] * crop.shape[1]
        if area > self._thumb_area:
            self.thumbnail, self._thumb_area = crop.copy(), area

    @property
    def mean(self) -> np.ndarray:
        return self.total / (np.linalg.norm(self.total) + 1e-9)


def assign_names(
    tracks: dict[int, Appearance],
    gallery: dict[str, np.ndarray],
    together: set[frozenset[int]],
    fixed: dict[int, str] | None = None,
) -> dict[int, str]:
    """Give each track a name. Nobody can be in two places at once.

    `gallery` holds several signatures per player, one per angle of the registration spin.
    `together` holds pairs of tracks that were in view at the same moment, so are two people.
    `fixed` holds names set by hand, which always win.
    """
    names = dict(fixed or {})
    taken = defaultdict(list)  # name -> tracks
    for track, name in names.items():
        taken[name].append(track)

    options = []
    for track, look in tracks.items():
        if track in names or look.total is None:
            continue
        for name, views in gallery.items():
            similarity = float((views @ look.mean).mean())
            # Long tracks have steadier averages, so let them choose first.
            options.append(
                (similarity + 0.02 * min(np.log1p(look.count), 5), similarity, track, name)
            )
    for _, similarity, track, name in sorted(options, reverse=True):
        clash = any(frozenset((track, other)) in together for other in taken[name])
        if track in names or clash or similarity < MIN_SIMILARITY:
            continue
        names[track] = name
        taken[name].append(track)
    return names
