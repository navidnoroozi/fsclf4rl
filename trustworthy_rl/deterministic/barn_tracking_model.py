"""Static BARN geometry and the autonomous trajectory-tracking benchmark (SI units)."""

import json
from pathlib import Path

import numpy as np

DIRECTIONS = np.array(
    [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]],
    dtype=float,
)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]
SECANT = 1 / np.cos(np.pi / 8)
BODY = 0.334
GOAL = np.array([-2.25, 13.0])
T, M, SPEED, LIMIT = 0.20, 4, 0.55, 0.68
R, S, C, DOMAIN = 0.10, 15.0, 10.0, 11.0
LOW, HIGH = 1.039, 1.041
GAIN = 1.0408  # simulator only
ALPHA, GAMMA, EFFORT = 0.15, 0.95, 0.60
DATA = Path(__file__).resolve().parent / "certificates"


def gauge(e):
    return float(np.max(DIRECTIONS @ e))


def _segment_clearances(begin, end, obstacles):
    """Minimum center-to-surface distance for each independent chord."""
    diff = end - begin
    rel = obstacles[:, None, :2] - begin
    lengths = np.einsum("ij,ij->i", diff, diff)
    t = np.clip(np.sum(rel * diff, axis=2) / np.where(lengths > 0, lengths, 1), 0, 1)
    return np.min(
        np.linalg.norm(rel - t[:, :, None] * diff, axis=2) - obstacles[:, None, 2], axis=0
    )


def clearance(points, obstacles):
    """Minimum center-to-obstacle-surface distance along the entire polyline."""
    points = np.asarray(points)
    return float(_segment_clearances(points[:-1], points[1:], obstacles).min())


class World:
    def __init__(self, number, data=DATA, speed=SPEED):
        raw = json.loads((Path(data) / f"barn_world_{number}.json").read_text())
        self.number = int(number)
        self.obstacles = np.asarray(raw["obstacles"])
        self.points = np.asarray(raw["waypoints"])
        self.arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.length = self.arc[-1]
        self.h = T * speed
        if not (
            0 < self.h < S
            and self.length < S
            and np.allclose(self.points[-1], GOAL)
            and np.all(np.diff(self.arc) > 0)
        ):
            raise ValueError("Invalid reference or speed")
        self.q = max(1 - ALPHA, 1 - self.h / (S * DOMAIN / C))
        self.lv = C * np.hypot(1 / R, 1 / R + 1 / S)
        self.dbar = T * (HIGH - LOW) * np.sqrt(2) * LIMIT
        self.delta = self.lv * M * self.dbar
        self.drop = C * (1 - self.q**M)
        self.tube = SECANT * R * DOMAIN / C
        self.reference_clearance = clearance(self.points, self.obstacles)
        self.arena_clearance = float(
            np.min(np.minimum(self.points - [-4.60, 0.0], [0.10, 14.0] - self.points))
        )
        if self.arena_clearance <= BODY + self.tube + self.h / 2:
            raise ValueError("The swept disk can reach the observation boundary")
        self.gap = self.reference_clearance - BODY - self.tube - self.h / 2
        self.clearance_method = "uniform tube"
        if self.gap <= 0:
            self.gap = self._phase_clearance()
            self.clearance_method = "phase-dependent chord bound"
        if not (
            self.delta < min(self.drop, DOMAIN - C)
            and self.gap > 0
            and self.h + ALPHA * self.tube <= T * LOW * LIMIT
        ):
            raise ValueError("Requested timing fails the uniform certificate")
        self.lsm = np.hypot(1, T * HIGH)
        self.cap = (C + (M - 1) * self.lv * 4 * (2 * S) + M * 2 * EFFORT * LIMIT) / (1 - GAMMA)

    def _phase_clearance(self):
        """Bound swept clearance for every starting phase, including between grid points.

        For phases within half a bin of its midpoint, both reference chord
        endpoints move by at most half the bin width. Convex interpolation
        preserves this bound. The larger endpoint error tube is bounded using
        the smallest possible successor phase. Beyond the grid the chord is
        stationary at the start or the goal and its tube can only shrink.
        """
        stop = self.length + self.h
        edges = np.linspace(0.0, stop, int(np.ceil(stop / 0.01)) + 1)
        widths = np.diff(edges)
        middle = edges[:-1] + widths / 2
        start = np.array([self.reference(s) for s in middle])
        end = np.array([self.reference(self.step_phase(s)) for s in middle])
        min_phase = np.maximum(0.0, edges[:-1] - self.h)
        tube = SECANT * R * (DOMAIN / C - min_phase / S)
        # Batching limits temporary pairwise-distance arrays for dense scenes.
        lower = np.inf
        for offset in range(0, len(middle), 128):
            batch = slice(offset, offset + 128)
            distance = _segment_clearances(start[batch], end[batch], self.obstacles)
            margin = distance - BODY - tube[batch] - widths[batch] / 2
            lower = min(lower, float(margin.min()))
        return lower

    def reference(self, s):
        d = self.length - s
        return np.array([np.interp(d, self.arc, col) for col in self.points.T])

    def step_phase(self, s):
        return np.sign(s) * max(0, abs(s) - self.h)

    def advance(self, z, u, gain):
        return np.r_[z[:2] + T * gain * u, self.step_phase(z[2])]

    def error(self, z):
        return (z[:2] + GOAL) - self.reference(z[2])

    def value(self, z):
        return C * (gauge(self.error(z)) / R + abs(z[2]) / S)

    def features(self, z):
        return np.r_[np.abs(self.error(z)) / R, abs(z[2]) / S]

    def coords(self, e, s):
        return np.r_[self.reference(s) - GOAL + e, s]


class Measurements:
    """Interval prior intersected pointwise with all measured Euclidean balls."""

    def __init__(self, world):
        self.world = world
        # Separate calibration at the resting goal. The bounded output error
        # makes the observed gain 1.040, given the simulated true gain.
        u = np.array([0.60, 0.0])
        z = np.zeros(3)
        y = world.advance(z, u, 1.040)
        self.rows = [(np.r_[z, u], y, T * 0.60 * 0.001)]

    def arrays(self):
        loc, obs, nu = zip(*self.rows)
        return np.array(loc), np.array(obs), np.array(nu)

    def fit(self):
        loc, obs, _ = self.arrays()
        v = T * loc[:, 3:]
        return float(np.clip(np.sum(v * (obs[:, :2] - loc[:, :2])) / np.sum(v * v), LOW, HIGH))

    def radius(self, z, u, model, records):
        v = np.r_[T * u, 0.0]
        vnorm = np.linalg.norm(v)
        if vnorm == 0:
            return 0.0
        base = self.world.advance(z, u, model)
        loc, obs, nu = records
        rad = nu + self.world.lsm * np.linalg.norm(loc - np.r_[z, u], axis=1)
        offset = obs - base
        direction = v / vnorm
        center = offset @ direction
        perpendicular = offset - center[:, None] * direction
        rem = rad**2 - np.sum(perpendicular**2, axis=1)
        if rem.min() < -1e-10:
            raise ArithmeticError("Inconsistent transition measurements")
        half = np.sqrt(np.maximum(rem, 0))
        left = max((LOW - model) * vnorm, np.max(center - half))
        right = min((HIGH - model) * vnorm, np.min(center + half))
        if left > right + 1e-10:
            raise ArithmeticError("Empty pointwise uncertainty set")
        return float(max(abs(left), abs(right)))


def interval_errors(world, states, positions):
    """Exact maximum translational error per interval of the two polygonal curves."""
    knots = world.length - world.arc
    peaks = []
    for z, nxt, a, b in zip(states[:-1], states[1:], positions[:-1], positions[1:]):
        s0, s1 = z[2], nxt[2]
        # Include the stop at the goal if it is reached before the sample ends.
        interior = knots[(knots < s0) & (knots >= s1)]
        times = np.r_[0.0, (s0 - interior) / world.h, 1.0]
        distances = []
        for t in np.clip(times, 0, 1):
            ref = world.reference(max(s0 - world.h * t, 0))
            distances.append(np.linalg.norm((1 - t) * a + t * b - ref))
        peaks.append(max(distances))
    return np.array(peaks)
