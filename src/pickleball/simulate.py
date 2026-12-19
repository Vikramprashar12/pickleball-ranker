"""Simulated doubles rallies seen by a phone behind the baseline.

Balls fly and bounce in 3D and are projected through a pinhole camera, so the analysis can be
scored against known answers without any footage. It has no drag, spin or occlusion, so real
video will be harder than this.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .court import FAR, KITCHEN, LENGTH, NEAR, NET_Y, WIDTH, Court, other
from .detections import BALL, PLAYER, Detections
from .events import BALL_DIAMETER

G = 9.81
NET_HEIGHT = 0.914


class Camera:
    def __init__(self, position=(WIDTH / 2, -5.5, 3.0), look_at=(WIDTH / 2, 5.5, 0.6), focal=1400):
        self.position = np.array(position, float)
        self.size = (1920, 1080)
        self.focal = focal
        forward = np.array(look_at, float) - self.position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        self.axes = np.stack([right, np.cross(forward, right), forward])

    def project(self, point) -> tuple[np.ndarray, float]:
        x, y, z = self.axes @ (np.asarray(point, float) - self.position)
        centre = np.array(self.size) / 2
        return centre + self.focal * np.array([x, y]) / z, z

    def corners(self):
        ground = [(0, 0), (WIDTH, 0), (WIDTH, LENGTH), (0, LENGTH)]
        return [tuple(self.project((*g, 0))[0]) for g in ground]


@dataclass
class TrueShot:
    time: float
    track: int
    side: str
    type: str
    volley: bool


@dataclass
class TrueRally:
    shots: list[TrueShot] = field(default_factory=list)
    winner: str = ""
    ending: str = ""


TEAMS = {NEAR: (1, 2), FAR: (3, 4)}


class Simulator:
    def __init__(self, seed=0, fps=60.0, pixel_noise=1.0, miss_rate=0.1, camera=None):
        self.rng = np.random.default_rng(seed)
        self.fps = fps
        self.noise = pixel_noise
        self.miss_rate = miss_rate
        self.camera = camera or Camera()
        self.court = Court.from_corners(self.camera.corners())

    def session(self, rallies=20) -> tuple[Detections, list[TrueRally]]:
        self.ball: list[tuple[float, np.ndarray]] = []
        self.moves = {t: [] for side in TEAMS for t in TEAMS[side]}
        truth, t, server = [], 1.0, NEAR
        for _ in range(rallies):
            rally, t = self._rally(t, server)
            truth.append(rally)
            server = rally.winner
            t += self.rng.uniform(5, 8)
        return self._render(t), truth

    # Playing

    def _rally(self, t, server):
        rng = self.rng
        rally = TrueRally(ending=str(rng.choice(["winner", "out", "net"], p=[0.4, 0.35, 0.25])))
        length = int(rng.integers(2, 11))
        for side in (NEAR, FAR):
            back = side != server
            for track, x in zip(TEAMS[side], (1.7, 4.4), strict=True):
                depth = -0.3 if side == server or x > 3 else NET_Y - KITCHEN - 0.3
                depth = -0.3 if not back else depth
                self.moves[track].append((t - 1.0, self._spot(x, depth, side)))
        x = rng.uniform(3.6, 5.6) if server == NEAR else rng.uniform(0.5, 2.5)
        ball = np.array([*self._spot(x, -0.1, server), 0.8])
        side, bounced = server, True
        # The server holds the ball in plain view before hitting it.
        for s in np.arange(-0.5, 0, 1 / self.fps):
            self.ball.append((t + s, ball + [0, 0, 0.2 * s]))

        for n in range(length):
            last = n == length - 1
            track = self._hitter(side, ball)
            kind = self._kind(n, side, ball)
            if last and rally.ending == "out" and kind in ("dink", "drop"):
                kind = "drive"  # a ball that sails long wasn't a soft one
            rally.shots.append(TrueShot(t, track, side, kind, volley=n > 0 and not bounced))
            self.moves[track].append((t, self._stance(ball, side)))
            if last and rally.ending == "net":
                self._into_net(t, ball, side)
                rally.winner = other(side)
                return rally, t + 1.5
            target, flight, volleyed = self._aim(kind, ball, side, last, rally.ending)
            velocity = self._launch(ball, target, flight)
            self._fly(t, ball, velocity, flight)
            t += flight
            if volleyed:
                ball, bounced = target, False
            else:
                velocity = (velocity - [0, 0, G * flight]) * [0.75, 0.75, -0.65]
                landed = np.array([target[0], target[1], 0.0])
                air = 2 * velocity[2] / G
                wait = air if last else min(0.6 * air, 0.5)
                self._fly(t, landed, velocity, wait)
                if last:
                    self._fly(
                        t + wait,
                        landed + velocity * [wait, wait, 0],
                        velocity * [0.6, 0.6, 0.0],
                        0.0,
                    )
                    rally.winner = side if rally.ending == "winner" else other(side)
                    return rally, t + wait
                ball = landed + velocity * wait - [0, 0, G * wait**2 / 2]
                t += wait
                bounced = True
            side = other(side)
        raise AssertionError("unreachable")

    def _kind(self, n, side, ball):
        if n < 2:
            return ("serve", "return")[n]
        from_net = abs(ball[1] - NET_Y)
        if ball[2] > 1.9:
            return "smash"
        if from_net < KITCHEN + 1.0:
            return str(self.rng.choice(["dink", "drive", "lob"], p=[0.7, 0.2, 0.1]))
        return str(self.rng.choice(["drop", "drive", "lob"], p=[0.5, 0.4, 0.1]))

    def _aim(self, kind, ball, side, last, ending):
        """Landing point, flight time, and whether the other side takes it out of the air."""
        rng, there = self.rng, other(side)
        x = rng.uniform(0.7, WIDTH - 0.7)
        if last and ending == "out":
            if rng.random() < 0.5:
                spot = self._spot(x, -rng.uniform(0.4, 1.5), there)
            else:
                wide = rng.uniform(0.4, 1.2)
                spot = self._spot(rng.choice([-wide, WIDTH + wide]), rng.uniform(1, 4), there)
            flight = {"lob": 1.8, "smash": 0.6, "drive": 0.8}.get(kind, 1.1)
            return np.array([*spot, 0.0]), self._clear_net(ball, spot, flight), False
        if kind in ("dink", "drop"):
            spot = self._spot(x, NET_Y - rng.uniform(0.6, 1.8), there)
            flight = rng.uniform(0.7, 0.85) if kind == "dink" else rng.uniform(1.0, 1.2)
        elif kind == "lob":
            spot, flight = self._spot(x, rng.uniform(0.6, 2.5), there), rng.uniform(1.75, 2.0)
        elif kind == "drive" and not last:
            spot = self._spot(x, NET_Y - KITCHEN - 0.2, there)
            target = np.array([*spot, rng.uniform(0.8, 1.2)])
            distance = np.hypot(*(spot - ball[:2]))
            return target, max(distance / rng.uniform(11, 15), 0.28), True
        elif kind in ("drive", "smash"):
            spot = self._spot(x, rng.uniform(0.7, 3.0), there)
            flight = np.hypot(*(spot - ball[:2])) / (13 if kind == "drive" else 17)
        else:
            spot, flight = self._spot(x, rng.uniform(0.6, 3.0), there), rng.uniform(1.0, 1.2)
        return np.array([*spot, 0.0]), self._clear_net(ball, spot, flight), False

    @staticmethod
    def _clear_net(ball, spot, flight):
        share = (NET_Y - ball[1]) / (spot[1] - ball[1])
        while True:
            up = -ball[2] / flight + G * flight / 2
            s = share * flight
            if ball[2] + up * s - G * s**2 / 2 > NET_HEIGHT + 0.1:
                return flight
            flight *= 1.04

    def _into_net(self, t, ball, side):
        direction = 1 if side == NEAR else -1
        target = np.array([ball[0] + self.rng.uniform(-0.8, 0.8), NET_Y - 0.05 * direction, 0.55])
        flight = max(np.hypot(*(target - ball)[:2]) / 11, 0.15)
        self._fly(t, ball, self._launch(ball, target, flight), flight)
        drop = np.sqrt(2 * target[2] / G)
        back = np.array([0, -0.7 * direction, 0.0])
        self._fly(t + flight, target, back, drop)
        self._fly(t + flight + drop, (target + back * drop) * [1, 1, 0], back + [0, 0, 2.0], 0.4)

    def _hitter(self, side, ball):
        return min(TEAMS[side], key=lambda tr: abs(self.moves[tr][-1][1][0] - ball[0]))

    @staticmethod
    def _spot(x, depth, side):
        return np.array([x, depth if side == NEAR else LENGTH - depth])

    def _stance(self, ball, side):
        behind = -0.3 if side == NEAR else 0.3
        return ball[:2] + [-0.5 if ball[0] > WIDTH / 2 else 0.5, behind]

    @staticmethod
    def _launch(start, target, flight):
        v = (target - start) / flight
        v[2] += G * flight / 2
        return v

    def _fly(self, t, start, velocity, duration):
        first = self.ball[-1][0] + 1 / self.fps if self.ball else t
        first = max(first, t) if t - first > 0.2 else first
        for s in np.arange(first, t + duration, 1 / self.fps):
            dt = max(s - t, 0)
            self.ball.append((s, start + velocity * dt - [0, 0, G * dt**2 / 2]))

    # Filming

    def _render(self, end) -> Detections:
        rng = self.rng
        times = np.arange(0, end, 1 / self.fps)
        rows = []
        tracks = {
            track: np.stack(
                [np.interp(times, [m[0] for m in moves], [m[1][a] for m in moves]) for a in (0, 1)],
                axis=1,
            )
            for track, moves in self.moves.items()
        }
        for track, path in tracks.items():
            for f, (x, y) in enumerate(path):
                foot, depth = self.camera.project((x, y, 0))
                head, _ = self.camera.project((x, y, 1.75))
                half = 0.3 * self.camera.focal / depth
                box = np.array([foot[0] - half, head[1], foot[0] + half, foot[1]])
                rows.append((f, PLAYER, track, *(box + rng.normal(0, 2 * self.noise, 4)), 0.9))
        for t, p in self.ball:
            f = round(t * self.fps)
            if f >= len(times) or rng.random() < self.miss_rate:
                continue
            centre, depth = self.camera.project(p)
            if not (0 <= centre[0] < 1920 and 0 <= centre[1] < 1080):
                continue
            centre = centre + rng.normal(0, self.noise, 2)
            half = BALL_DIAMETER * self.camera.focal / depth / 2 + rng.normal(0, 0.5)
            conf = rng.uniform(0.35, 0.9)
            rows.append((f, BALL, -1, *(centre - half), *(centre + half), conf))
        for f in rng.integers(0, len(times), len(times) // 40):  # false alarms
            c = rng.uniform([0, 0], [1920, 1080])
            rows.append((f, BALL, -1, *(c - 5), *(c + 5), rng.uniform(0.2, 0.5)))
        return Detections.from_rows(times, self.camera.size, rows)
