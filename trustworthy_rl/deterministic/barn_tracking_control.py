"""Finite-block optimization and value fitting for the BARN tracking study."""

import numpy as np
from scipy.optimize import linprog, nnls

from .barn_tracking_model import (
    ALPHA,
    C,
    DIRECTIONS,
    DOMAIN,
    EFFORT,
    GAMMA,
    GAIN,
    HIGH,
    LIMIT,
    LOW,
    M,
    R,
    S,
    SECANT,
    T,
    gauge,
)

TOL = 2e-8


def block(world, z, gain, weights, mode, measurements=None):
    """Solve feasibility first, then minimize in displacements from that solution.

    The second LP gives a global lower bound. Accept its solution only after
    testing the manuscript's Euclidean intermediate and prediction-ball checks.
    """
    phases = [z[2]]
    for _ in range(M):
        phases.append(world.step_phase(phases[-1]))
    current = world.value(z)
    records = measurements.arrays() if mode == 4 else None
    n = 5 * M + 2
    absolute = 2 * M
    gauges = 4 * M
    final = 5 * M
    obj = np.zeros(n)
    obj[absolute:gauges] = EFFORT
    obj[gauges : gauges + M - 1] = C / R
    obj[final:] = GAMMA * weights[:2] / R
    const = (
        current + C * sum(abs(s) for s in phases[1:M]) / S + GAMMA * weights[2] * abs(phases[M]) / S
    )
    if SECANT * sum(weights[:2]) + weights[2] >= world.cap:
        raise ValueError("The projection is active; a different LP is required")

    def solve(seed, feasibility):
        rows, rhs = [], []

        def add(coeff, upper):
            rows.append(coeff)
            rhs.append(upper)

        for k in range(2 * M):
            for sign in (-1, 1):
                row = np.zeros(n)
                row[k], row[absolute + k] = sign, -1
                add(row, -sign * seed.ravel()[k])
        for j in range(1, M + 1):
            ebase = world.error(np.r_[z[:2] + T * gain * seed[:j].sum(axis=0), phases[j]])
            for direction in DIRECTIONS:
                row = np.zeros(n)
                row[: 2 * j] = np.tile(T * gain * direction, j)
                row[gauges + j - 1] = -1
                add(row, -direction @ ebase)
            bound = R * (DOMAIN / C - abs(phases[j]) / S)
            if j == M:
                bound = min(bound, R * (world.q**M * current / C - abs(phases[j]) / S))
            if feasibility:
                bound = min(bound, (1 - ALPHA) ** j * gauge(world.error(z)))
            row = np.zeros(n)
            row[gauges + j - 1] = 1
            add(row, max(0, bound) if -1e-13 < bound < 0 else bound)
            if j == M:
                for k in range(2):
                    for sign in (-1, 1):
                        row = np.zeros(n)
                        row[k : 2 * j : 2] = sign * T * gain
                        row[final + k] = -1
                        add(row, -sign * ebase[k])
        lows = np.r_[-LIMIT - seed.ravel(), np.zeros(n - 2 * M)]
        highs = np.r_[
            LIMIT - seed.ravel(),
            np.full(2 * M, LIMIT),
            np.full(M, R * DOMAIN / C),
            np.full(2, R * DOMAIN / C),
        ]
        A, b = np.array(rows), np.array(rhs)
        res = linprog(
            np.zeros(n) if feasibility else obj,
            A_ub=A,
            b_ub=b,
            bounds=np.c_[lows, highs],
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not res.success:
            raise RuntimeError(res.message)
        dual = np.minimum(res.ineqlin.marginals, 0)
        reduced = obj - A.T @ dual
        lower = const + b @ dual + np.minimum(reduced * lows, reduced * highs).sum()
        return seed + res.x[: 2 * M].reshape(M, 2), float(lower)

    def verify(commands):
        if np.max(np.abs(commands)) > LIMIT + TOL:
            raise ArithmeticError("Input constraint")
        states = [z]
        errors, costs = [], []
        err = 0.0
        for j, u in enumerate(commands, 1):
            p = states[-1]
            if mode == 4:
                err += measurements.radius(p, u, gain, records)
            elif mode == 3:
                err += T * max(gain - LOW, HIGH - gain) * np.linalg.norm(u)
            costs.append(world.value(p) + EFFORT * np.abs(u).sum())
            p = world.advance(p, u, gain)
            states.append(p)
            errors.append(err)
            if world.value(p) + world.lv * err > DOMAIN + TOL:
                raise ArithmeticError("Prediction-ball inclusion")
            if j < M and np.linalg.norm(p) > 4 * np.linalg.norm(z) + TOL:
                raise ArithmeticError("Intermediate state bound")
        if world.value(p) > world.q**M * current + TOL:
            raise ArithmeticError("Terminal contraction")
        cost = sum(costs) + GAMMA * float(world.features(p) @ weights)
        return float(cost), np.array(states), errors

    feasible, _ = solve(np.zeros((M, 2)), True)
    first, first_states, first_errors = verify(feasible)
    lower = current  # The first stage alone bounds every admissible objective below.
    try:
        proposal, dual_lower = solve(feasible, False)
        lower = max(lower, dual_lower)
        cost, states, errors = verify(proposal)
    except (RuntimeError, ArithmeticError):
        return feasible, first_states, first_errors, first, max(0.0, first - lower)
    if min(first, cost) < lower - 1e-6:
        raise ArithmeticError("Inconsistent primal and dual objectives")
    if cost <= first:
        return proposal, states, errors, cost, max(0.0, cost - lower)
    return feasible, first_states, first_errors, first, max(0.0, first - lower)


def train(world, samples, iterations, seed):
    if samples < 4 or iterations < 1:
        raise ValueError("Use at least four samples and one iteration")
    rng = np.random.default_rng(seed)
    states = [world.coords(np.zeros(2), 0)]
    while len(states) < samples:
        s = rng.uniform(-S, S)
        e = rng.uniform(-R, R, 2)
        z = world.coords(e, s)
        if world.value(z) <= C:
            states.append(z)
    design = np.array([world.features(z) for z in states])
    weights = np.zeros(3)
    history = []
    for _ in range(iterations):
        targets, gaps = [], []
        for z in states:
            _, _, _, value, gap = block(world, z, GAIN, weights, 1)
            targets.append(value)
            gaps.append(gap)
        targets = np.array(targets)
        loss_before = np.mean((design @ weights - targets) ** 2)
        weights, _ = nnls(design, targets)
        # Each component |e_i| <= gauge(e), so this upper bound holds on Omega.
        U = max(sum(weights[:2]), weights[2])
        old_bound = history[-1]["U"] if history else 0.
        Q = M * (DOMAIN + 2 * EFFORT * LIMIT) + GAMMA * old_bound
        residual = max(U, M * (DOMAIN + 2 * EFFORT * LIMIT) + GAMMA * U)
        history.append(
            dict(
                weights=weights.tolist(),
                targets=targets.tolist(),
                sample_gaps=gaps,
                loss_before=float(loss_before),
                loss_after=float(np.mean((design @ weights - targets) ** 2)),
                U=float(U),
                epsilon=float(max(U, Q)),
                delta=float(Q),
                residual=float(residual),
            )
        )
    return weights, dict(samples=np.array(states).tolist(), history=history)
