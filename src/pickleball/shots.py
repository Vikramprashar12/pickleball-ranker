"""Name each shot.

Serve, return and the volley flag follow from the order of events. The rest come from a
classifier. No labelled shots exist yet, so `RuleClassifier` uses hand-set thresholds. Anything
with the same `classify` method can replace it once there is data to train on.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from .court import KITCHEN, NET_Y, in_kitchen

GRAVITY = 9.81
BODY_HEIGHT = 1.7


class ShotType(StrEnum):
    SERVE = "serve"
    RETURN = "return"
    DRIVE = "drive"
    DROP = "drop"
    DINK = "dink"
    SMASH = "smash"
    LOB = "lob"


@dataclass
class ShotFeatures:
    origin: np.ndarray  # hitter's feet, court metres
    target: np.ndarray | None  # where it landed or was met by the opponent
    flight_time: float | None
    contact_height: float  # body heights
    end_height: float  # metres, 0 for a bounce
    bounced: bool

    @property
    def speed(self) -> float | None:
        """Average speed over the ground in metres per second."""
        if self.target is None or not self.flight_time:
            return None
        return float(np.hypot(*(self.target - self.origin)) / self.flight_time)

    @property
    def launch(self) -> float | None:
        """Upward speed at contact, from how long the ball stayed in the air."""
        if not self.flight_time:
            return None
        rise = self.end_height - self.contact_height * BODY_HEIGHT
        return rise / self.flight_time + GRAVITY * self.flight_time / 2

    @property
    def peak(self) -> float | None:
        """Highest point of the flight in metres."""
        if self.launch is None:
            return None
        return self.contact_height * BODY_HEIGHT + max(self.launch, 0) ** 2 / (2 * GRAVITY)


class ShotClassifier(Protocol):
    def classify(self, shot: ShotFeatures) -> ShotType: ...


class RuleClassifier:
    smash_contact = 1.05
    smash_speed = 9.0
    lob_peak = 3.2
    soft_speed = 8.0
    kitchen_speed = 11.0  # nothing hit harder than this drops into the kitchen softly
    kitchen_reach = 1.2  # metres behind the kitchen line that still counts as being up at it

    def classify(self, shot: ShotFeatures) -> ShotType:
        at_kitchen = abs(shot.origin[1] - NET_Y) <= KITCHEN + self.kitchen_reach
        if shot.speed is None:
            return ShotType.DINK if at_kitchen else ShotType.DRIVE
        if shot.contact_height >= self.smash_contact and shot.speed >= self.smash_speed:
            return ShotType.SMASH
        in_the_kitchen = shot.bounced and in_kitchen(shot.target)
        if in_the_kitchen and shot.speed < self.kitchen_speed:
            return ShotType.DINK if at_kitchen else ShotType.DROP
        if shot.peak >= self.lob_peak:
            return ShotType.LOB
        if at_kitchen and shot.speed < self.soft_speed:
            return ShotType.DINK
        return ShotType.DRIVE
