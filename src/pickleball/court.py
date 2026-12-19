"""Court geometry: image pixels to court metres.

Court coordinates are in metres. x runs left to right as the camera sees it, y runs from the
baseline nearest the camera (0) to the far baseline (13.41). The net is halfway.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

WIDTH = 6.096
LENGTH = 13.4112
NET_Y = LENGTH / 2
KITCHEN = 2.1336

NEAR = "near"
FAR = "far"


def other(side: str) -> str:
    return FAR if side == NEAR else NEAR


@dataclass(frozen=True)
class Court:
    matrix: np.ndarray

    @classmethod
    def from_corners(cls, corners) -> Court:
        """Corners in pixels: near-left, near-right, far-right, far-left."""
        pts = np.asarray(corners, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError("Need exactly four (x, y) corners")
        if not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
            raise ValueError("The corners cross over. Tap them in order around the court")
        if pts[:2, 1].min() <= pts[2:, 1].max():
            raise ValueError("The near corners must be lower in the picture than the far ones")
        if pts[0, 0] >= pts[1, 0] or pts[3, 0] >= pts[2, 0]:
            raise ValueError("Left and right corners are swapped")
        target = np.float32([[0, 0], [WIDTH, 0], [WIDTH, LENGTH], [0, LENGTH]])
        return cls(cv2.getPerspectiveTransform(pts, target))

    def locate(self, xy) -> np.ndarray:
        """Ground position of one pixel. NaN for pixels on or above the horizon.

        Only valid for things touching the ground: feet and bounces, not a ball in flight.
        """
        x, y, w = self.matrix @ np.array([xy[0], xy[1], 1.0])
        if w * self._front <= 0 or abs(w) < 1e-9:
            return np.array([np.nan, np.nan])
        return np.array([x / w, y / w])

    def pixel(self, xy) -> np.ndarray:
        """Where a ground position appears in the image."""
        x, y, w = np.linalg.inv(self.matrix) @ np.array([xy[0], xy[1], 1.0])
        return np.array([x / w, y / w])

    def pixels_per_metre(self, y: float) -> float:
        """Size of one metre, measured across the court, at a given depth."""
        left, right = self.pixel((WIDTH / 2 - 0.5, y)), self.pixel((WIDTH / 2 + 0.5, y))
        return float(np.hypot(*(right - left)))

    @cached_property
    def _scale(self) -> tuple[float, float]:
        """Metres per pixel grows in a straight line with depth: (value at y=0, slope)."""
        near, far = 1 / self.pixels_per_metre(0), 1 / self.pixels_per_metre(LENGTH)
        return near, (far - near) / LENGTH

    def depth_from_size(self, pixels, metres: float):
        """Court depth y at which an object of known size would look this big."""
        near, slope = self._scale
        return (metres / pixels - near) / slope

    def camera_distance(self, y: float) -> float:
        """Distance from the camera along the court, in metres."""
        near, slope = self._scale
        return float(y + near / slope)

    @cached_property
    def _front(self) -> float:
        """Sign of the homogeneous scale for ground in front of the camera."""
        p = np.linalg.inv(self.matrix) @ np.array([WIDTH / 2, 0.0, 1.0])
        return float(self.matrix[2] @ (p / p[2]))


def side_of(y: float) -> str:
    return NEAR if y < NET_Y else FAR


def margin_inside(xy) -> float:
    """Metres inside the lines. Negative means out by that much."""
    x, y = xy
    return float(min(x, WIDTH - x, y, LENGTH - y))


def in_kitchen(xy) -> bool:
    return margin_inside(xy) >= 0 and abs(xy[1] - NET_Y) <= KITCHEN


def depth_from_baseline(y: float, side: str) -> float:
    """Metres in front of a side's own baseline. Negative means behind it."""
    return y if side == NEAR else LENGTH - y


def on_or_near_court(xy, side_margin: float = 2.0, back_margin: float = 5.0) -> bool:
    """Players legally stand outside the lines, so this is wider than the court itself."""
    x, y = xy
    return bool(
        -side_margin <= x <= WIDTH + side_margin and -back_margin <= y <= LENGTH + back_margin
    )
