"""Parameterized Gymnasium plant, quadratic fs-CLF, and admissibility constraints."""

from math import hypot
from fractions import Fraction
import gymnasium as gym
import numpy as np
from scipy.optimize import brentq

T, GRAVITY, UMAX = 0.05, 9.81, 5.50
STAGE_INPUT_BOUND = 0.10 * UMAX**2
A0, DA = 1.5 * GRAVITY, 0.025
R, C = 17.0, 16.0
P = np.array([[2.0, 2.5], [2.5, 6.25]])
H = np.array([[1.0, 0.0], [1.0, 2.5]])
EIG, BASIS = np.linalg.eigh(P)
LG, LSM, LV, DBAR = 1.47, 1.48, 22.45, 0.0036
PRIOR_PAD = 0.001
STARTS = ((2.75, 0.0), (-1.6, 0.65))


def make_env(steps):
    """Gymnasium 1.2.2 Earth-gravity variant with an enlarged torque rating."""
    env = gym.make("Pendulum-v1", g=GRAVITY, max_episode_steps=steps)
    plant = env.unwrapped
    if (plant.m, plant.l, plant.dt, plant.max_speed) != (1.0, 1.0, T, 8.0):
        env.close()
        raise ValueError("Unexpected Pendulum-v1 physical parameters")
    plant.max_torque = UMAX
    plant.action_space = gym.spaces.Box(-UMAX, UMAX, shape=(1,), dtype=np.float32)
    return env


def step(x, u, a):
    theta, omega = np.moveaxis(np.asarray(x), -1, 0)
    speed = np.clip(omega + T * (a * np.sin(theta) + 3 * u), -8, 8)
    return np.stack((theta + T * speed, speed), axis=-1)


def ball_margin(x, radius):
    """Signed feasibility test for an entire Euclidean ball in the ellipse V <= R.

    The inexpensive upper bound settles strict interior points. Otherwise calculate
    the exact maximum using the two-dimensional trust-region optimality equations.
    Both paths give the same zero-superlevel set.
    """
    y = BASIS.T @ x
    w = EIG * y
    margin = R - y @ w
    conservative = margin - 2 * radius * np.linalg.norm(w) - EIG[-1] * radius**2
    if radius == 0 or conservative > 0.01:
        return conservative
    # In eigen-coordinates maximize (y+v)' diag(EIG)(y+v) on |v|=radius.
    gap = EIG[-1] - EIG[0]
    if w[1] == 0 and abs(w[0]) <= gap * radius:
        v0 = w[0] / gap
        v = np.array([v0, np.sqrt(max(0.0, radius**2 - v0**2))])
    else:

        def distance(lam):
            if lam == 0:
                return np.inf if w[1] else abs(w[0]) / gap - radius
            return hypot(w[0] / (lam + gap), w[1] / lam) - radius

        lam = brentq(
            distance,
            0.0,
            2 * np.linalg.norm(w) / radius + 1.0,
            xtol=np.finfo(float).tiny,
        )
        v = w / np.array([lam + gap, lam])
    return R - (y + v) @ (EIG * (y + v))


def verify_matrix_bounds():
    """Sylvester's criterion on rational 2-by-2 matrices used in the proof."""
    f = Fraction
    eye = np.eye(2, dtype=int)

    def positive(matrix):
        return matrix[0, 0] > 0 and matrix[0, 0] * matrix[1, 1] > matrix[0, 1] ** 2

    t, gain, lam = f(1, 20), f(2, 5), f(98, 100)
    den = 1 + t * gain
    matrix = np.array([[2, f(5, 2)], [f(5, 2), f(25, 4)]], dtype=object)
    contraction = np.array([[1 / den, t * gain * lam / den], [0, lam]], dtype=object)
    amax = f(1474, 100)
    jac = np.array([[1 + t * t * amax, t], [t * amax, 1]], dtype=object)
    joint = np.column_stack((jac, [3 * t * t, 3 * t]))
    bounds = (
        matrix - f(84, 100) * eye,
        f(741, 100) * eye - matrix,
        f(98, 100) * eye - contraction.T @ contraction,
        f(147, 100) ** 2 * eye - jac @ jac.T,
        f(148, 100) ** 2 * eye - joint @ joint.T,
    )
    if not all(positive(mat) for mat in bounds):
        raise ValueError("A matrix inequality in the common certificate fails")
    gain_squared = (gain**2 / den) ** 2 + (gain / t * (lam / den - 1)) ** 2
    if 17 * gain_squared >= (f(1620, 100) - amax) ** 2:
        raise ValueError("Reachable interval fails to include the certified section")


class Certificate:
    """Domain-wide analytic certificate and the interface used by the PoC BlockSolver."""

    m, umax, si = 1, UMAX, False
    scales = np.array([np.sqrt(R), np.sqrt(2 * R) * 0.4])

    def __init__(self, M=4, gamma=0.95):
        if not 2 <= M <= 100 or not 0 < gamma < 1:
            raise ValueError("Require 2 <= M <= 100 and 0 < gamma < 1")
        verify_matrix_bounds()
        self.M, self.gamma = M, gamma
        self.data = None
        self.rate = 0.98**M
        self.delta = DBAR * np.cumsum(np.r_[0.0, LG ** np.arange(M)])
        self.Delta0 = LV * self.delta[-1]
        self.b = 3.0
        self.cap = (
            C + (M - 1) * 7.41 * self.b**2 * C / 0.84 + M * STAGE_INPUT_BOUND
        ) / (1 - gamma)
        gain = 0.4
        lam = 0.98
        den = 1 + T * gain
        F = np.array([[1 / den, T * gain * lam / den], [0, lam]])
        reachable = (
            np.sqrt(R) * hypot(gain**2 / den, gain / T * (lam / den - 1)) + A0 + DA
        )
        Ax = np.array([[1 + T * T * (A0 + DA), T], [T * (A0 + DA), 1.0]])
        Bu = np.array([3 * T * T, 3 * T])
        checks = [
            EIG[0] > 0.84,
            EIG[1] < 7.41,
            EIG[1] < self.b**2 * EIG[0],
            2 * np.sqrt(R * EIG[1]) < LV,
            np.linalg.norm(F, 2) ** 2 < 0.98,
            reachable < 3 * self.umax,
            self.scales[1] + T * (A0 + DA + 3 * self.umax) < 8,
            np.linalg.norm(Ax, 2) < LG,
            np.linalg.norm(np.column_stack([Ax, Bu]), 2) < LSM,
            2 * T * DA * hypot(1, T) + PRIOR_PAD < DBAR,
            (np.sqrt(C) + np.sqrt(EIG[-1]) * self.delta[-1]) ** 2 < R,
            self.Delta0 < C * (1 - self.rate),
        ]
        if not all(checks):
            raise ValueError(
                "Selected block length or model data fail the uniform certificate"
            )
        self.vartheta = (1 + self.Delta0 / (C * (1 - self.rate))) / 2
        self.a = self.Delta0 / (self.vartheta * (1 - self.rate))
        self.tilde = self.vartheta + (1 - self.vartheta) * self.rate

    def V(self, x):
        return np.einsum("...i,ij,...j->...", x, P, x)

    def gradV(self, x):
        return 2 * np.asarray(x) @ P

    def predict(self, x, U, parameter, derivatives=False):
        X = np.empty((self.M + 1, 2))
        X[0] = x
        if derivatives:
            S = np.zeros((self.M + 1, 2, self.M))
        for j, u in enumerate(np.ravel(U)):
            q, w = X[j]
            free = w + T * (parameter * np.sin(q) + 3 * u)
            w1 = min(8.0, max(-8.0, free))
            X[j + 1] = [q + T * w1, w1]
            if derivatives:
                if abs(free) < 8:
                    S[j + 1, 1] = S[j, 1] + T * parameter * np.cos(q) * S[j, 0]
                    S[j + 1, 1, j] += 3 * T
                S[j + 1, 0] = S[j, 0] + T * S[j + 1, 1]
        return (X, S) if derivatives else X

    def radii(self, X, U, a, nested):
        d = self.data.radius(X[:-1], np.ravel(U), a, nested)
        out = np.zeros(self.M + 1)
        for j in range(self.M):
            out[j + 1] = LG * out[j] + d[j]
        return out

    def margins(self, x, U, a, nested, nominal_only):
        X = self.predict(x, U, a)
        errors = np.zeros(self.M + 1) if nominal_only else self.radii(X, U, a, nested)
        v0 = self.V(x)
        norm_bound = self.b**2 * np.dot(x, x)
        domains = (
            R - self.V(X[1:])
            if nominal_only
            else np.array(
                [ball_margin(z, r) for z, r in zip(X[1:], errors[1:], strict=True)]
            )
        )
        mid = norm_bound - np.sum(X[1:-1] ** 2, axis=1)
        # Relative scaling only conditions the numerical inequalities.
        return np.r_[
            domains / R,
            mid / (norm_bound if norm_bound else 1.0),
            (self.rate * v0 - self.V(X[-1])) / (v0 if v0 else 1.0),
        ]

    def constraints(self, x, U, a, nested, nominal_only=False):
        return self.margins(x, U, a, nested, nominal_only)


class Observations:
    """Prior segment intersected with the Euclidean data balls in (nested uncertainty)."""

    def __init__(self, z, y, nu):
        self.z = np.asarray(z, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.nu = np.asarray(nu, dtype=float)

    def append(self, z, y, nu):
        self.z = np.concatenate([self.z, z])
        self.y = np.concatenate([self.y, y])
        self.nu = np.r_[self.nu, np.broadcast_to(nu, len(z))]

    def fit(self, previous):
        # Saturated transitions do not identify the unsaturated slope.
        sel = np.abs(self.y[:, 1]) + self.nu < 8
        z, y = self.z[sel], self.y[sel, 1]
        f = T * np.sin(z[:, 0])
        if f @ f < 1e-15:
            return previous
        coefficient = f @ (y - z[:, 1] - 3 * T * z[:, 2]) / (f @ f)
        return float(np.clip(coefficient, A0 - DA, A0 + DA))

    def radius(self, x, u, a, nested):
        """Exact interval formula in real arithmetic. Batch rows are candidate blocks."""
        lo = step(x, u, A0 - DA)
        hi = step(x, u, A0 + DA)
        h = step(x, u, a)
        direction = np.array([T, 1.0]) / np.hypot(T, 1)
        axis = np.array([direction[1], -direction[0]])
        t0, t1 = (lo - h) @ direction, (hi - h) @ direction
        left, right = np.minimum(t0, t1), np.maximum(t0, t1)
        left -= PRIOR_PAD
        right += PRIOR_PAD
        if nested:
            z = np.column_stack([x, u])
            diff = self.y[None, :, :] - h[:, None, :]
            radius = self.nu + LSM * np.linalg.norm(z[:, None, :] - self.z, axis=-1)
            along, perp = diff @ direction, diff @ axis
            disc = (radius - abs(perp)) * (radius + abs(perp))
            if np.any(disc < -1e-13):
                raise ArithmeticError("Empty intersection with a data ball")
            width = np.sqrt(np.maximum(0.0, disc))
            left = np.maximum(left, np.max(along - width, axis=1))
            right = np.minimum(right, np.min(along + width, axis=1))
            if np.any(left - right > 1e-12):
                raise ArithmeticError("Empty prior/data intersection")
        return np.maximum(abs(left), abs(right)) + 1e-13
