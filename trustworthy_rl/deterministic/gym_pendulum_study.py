"""Run Algorithms 1--4 with the registered Farama Pendulum-v1 environment."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import scipy
from scipy.optimize import nnls

from .certified_benchmarks import GAMMA
from .certified_control import Approximation, BlockSolver
from scipy.optimize import minimize
from .gym_pendulum_model import (
    A0,
    C,
    DA,
    GRAVITY,
    UMAX,
    T,
    STAGE_INPUT_BOUND,
    make_env,
    H,
    ball_margin,
    R,
    STARTS,
    Certificate,
    Observations,
    step,
)

NU = 0.001  # Includes simulator arithmetic with a float32 action.
FAMILIES = ("poly", "pwa", "relu")


def reset(env, x):
    env.reset(seed=0)
    env.unwrapped.state = np.array(x, dtype=float)


def apply(env, x, u):
    action = np.array([u], dtype=np.float32)
    _, _, terminated, truncated, _ = env.step(action)
    measured = env.unwrapped.state.copy()
    actual_u = float(action[0])
    if np.linalg.norm(measured - step(x, actual_u, A0)) > NU:
        raise ArithmeticError("Gym step lies outside the observation error allowance")
    if terminated:
        raise ArithmeticError("Unexpected simulator termination")
    return measured, truncated


def sample_states(rng, level, count):
    phi = rng.uniform(-np.pi, np.pi, count)
    r = np.sqrt(level * rng.random(count))
    return np.column_stack((r * np.cos(phi), r * np.sin(phi))) @ np.linalg.inv(H).T


def calibration(e, env, rng, count, bias):
    states = sample_states(rng, C / 4, count)
    commands = rng.uniform(-1, 1, count).astype(np.float32).astype(float)
    obs = []
    for x, u in zip(states, commands, strict=True):
        pred = step(x, u, A0)
        if ball_margin(pred, e.delta[1]) < 0:
            raise RuntimeError("Unsafe calibration reset")
        reset(env, x)
        y, _ = apply(env, x, u)
        y[1] += bias * np.sin(x[0])
        obs.append(y)
    return Observations(
        np.column_stack((states, commands)), obs, np.full(count, NU + bias)
    )


class StudySolver(BlockSolver):
    def objective(self, x, u):
        q, gradient = super().objective(x, u)
        if self.e.gamma != GAMMA:
            X, S = self.e.predict(x, u, self.parameter, True)
            correction = self.e.gamma - GAMMA
            q += correction * self.W(X[-1])
            gradient += correction * self.W.grad(X[-1]) @ S[-1]
        return q, gradient


def wire(u):
    return np.asarray(u).ravel().astype(np.float32).astype(float)


def solve(e, x, a, value, obs, robust, previous=None):
    begin = perf_counter()
    e.data = obs
    solver = StudySolver(e, a, value, nested=robust == 4, nominal_targets=not robust)

    def margins(t):
        return e.margins(x, t, a, robust == 4, not robust)

    def admissible(t):
        return np.all(np.isfinite(t)) and max(abs(t)) <= e.umax and min(margins(t)) >= 0

    bounds = [(-e.umax, e.umax)] * e.M
    seeds = [np.zeros(e.M), np.random.default_rng(2026).uniform(-1, 1, e.M)]
    if previous is not None:
        seeds.insert(0, np.array(previous))
    for seed in seeds:
        u0 = wire(seed)
        if admissible(u0):
            break
        # The auxiliary slack finds an initial point of the original feasibility problem.
        # A small interior request applies only to Phase I and absorbs action quantization.
        slack = max(0.0, -min(margins(u0))) + 0.001
        phase = minimize(
            lambda z: z[-1],
            np.r_[u0, slack],
            jac=lambda z: np.r_[np.zeros(e.M), 1.0],
            method="SLSQP",
            bounds=bounds + [(0, None)],
            constraints={
                "type": "ineq",
                "fun": lambda z: margins(z[:-1]) + z[-1] - 0.001,
            },
            options={"maxiter": 200, "ftol": 1e-11},
        )
        u0 = wire(phase.x[:-1])
        if admissible(u0):
            break
    else:
        raise RuntimeError(f"No verified feasible numerical block at {x}")
    q0 = solver.objective(x, u0)[0]
    phase_seconds = perf_counter() - begin
    result = solver.solve(x, previous=u0)
    chosen, q = u0, q0
    if result["U"] is not None:
        candidate = wire(result["U"])
        if not admissible(candidate):
            repaired = minimize(
                lambda t: np.dot(t - candidate, t - candidate),
                candidate,
                method="SLSQP",
                bounds=bounds,
                constraints={"type": "ineq", "fun": lambda t: margins(t) - 1e-6},
                options={"maxiter": 80, "ftol": 1e-11},
            )
            candidate = wire(repaired.x)
        if admissible(candidate):
            q1 = solver.objective(x, candidate)[0]
            if q1 <= q0:
                chosen, q = candidate, q1
    X = e.predict(x, chosen, a)
    err = e.radii(X, chosen, a, robust == 4) if robust else np.zeros(e.M + 1)
    return chosen, q, X, err, phase_seconds, perf_counter() - begin, u0, q0


def train(e, samples, a, family, iterations):
    basis = Approximation(e, family)
    features = basis.features(samples)
    value = Approximation(e, "zero")
    # Each state coordinate divided by its componentwise domain maximum is in [-1,1].
    # Nonnegative weights allow an analytic, featurewise upper bound over that box.
    directions = np.array([1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0)])
    if family == "poly":
        upper_features = directions**2
    else:
        if family == "relu":
            directions = np.tile(directions, 2)
        upper_features = np.concatenate(
            [np.maximum(directions - k, 0) for k in (0, 0.25, 0.5)]
        )
    upper = 0.0
    block_bound = e.M * (R + STAGE_INPUT_BOUND)
    history = []
    for _ in range(iterations):
        solves = [solve(e, x, a, value, None, 0) for x in samples]
        targets = np.array([s[1] for s in solves])
        before = np.sum((value(samples) - targets) ** 2)
        start = perf_counter()
        weights, _ = nnls(features, targets, maxiter=4000)
        updated = Approximation(e, family, weights)
        reg = perf_counter() - start
        new_upper = min(e.cap, float(upper_features @ weights))
        q_upper = block_bound + e.gamma * upper
        history.append(
            dict(
                before=before,
                after=np.sum((updated(samples) - targets) ** 2),
                reg_s=reg,
                target_s=[s[5] for s in solves],
                targets=targets,
                actions=[s[0] for s in solves],
                initial_actions=[s[6] for s in solves],
                gap=targets - e.V(samples),
                weights=weights,
                epsilon=max(new_upper, q_upper),
                policy_gap=q_upper,
                residual=max(new_upper, block_bound + e.gamma * new_upper),
            )
        )
        value, upper = updated, new_upper
    return value, history


def rollout(e, env, start, initial, value, alg, blocks):
    data = Observations(initial.z.copy(), initial.y.copy(), initial.nu.copy())
    a = data.fit(A0)
    reset(env, start)
    x = np.array(start, dtype=float)
    states, actions, costs, logs = [x.copy()], [], [0.0], []
    first_hit = 0 if abs(x[0]) <= 0.001 and abs(x[1]) <= 0.01 else None
    for k in range(blocks if first_hit is None else 0):
        begin = perf_counter()
        if alg == 4:
            candidate = data.fit(a)
            if A0 - DA <= candidate <= A0 + DA:
                a = candidate  # The analytic certificate covers this entire interval.
        u, q, pred, err, phase, inner, u0, q0 = solve(
            e, x, a, value, data, alg, previous=actions[-e.M :] if actions else None
        )
        ready = perf_counter() - begin
        local_z, local_y, residual = [], [], []
        vstart = e.V(x)
        for j, command in enumerate(u, start=1):
            y, truncated = apply(env, x, command)
            if truncated and not (k == blocks - 1 and j == e.M):
                raise RuntimeError("Attempted to cross the registered time limit")
            # Only a double-precision comparison allowance is used in this audit.
            if np.linalg.norm(y - pred[j]) > err[j] + 1e-12 or e.V(y) > R:
                raise ArithmeticError("Executed trajectory failed tube/domain audit")
            local_z.append([*x, command])
            local_y.append(y)
            residual.append(y - step(x, command, a))
            costs.append(costs[-1] + e.gamma**k * (e.V(x) + 0.10 * command**2))
            states.append(y.copy())
            actions.append(command)
            x = y
        if e.V(x) > min(C, e.rate * vstart + e.Delta0):
            raise ArithmeticError("Block-boundary certificate audit failed")
        tick = perf_counter()
        if alg == 4:
            data.append(local_z, local_y, NU)
        complete = ready + perf_counter() - tick
        logs.append(
            dict(
                a=a,
                u0=u0,
                q0=q0,
                q=q,
                err=err,
                pred=pred,
                residual=residual,
                phase_s=phase,
                inner_s=inner,
                ready_s=ready,
                complete_s=complete,
            )
        )
        if first_hit is None and abs(x[0]) <= 0.001 and abs(x[1]) <= 0.01:
            first_hit = k + 1
            break
    return dict(x=states, u=actions, J=costs, logs=logs, hit=first_hit)


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj.item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument(
        "--x1", nargs=2, type=float, default=STARTS[0], metavar=("THETA", "OMEGA")
    )
    p.add_argument(
        "--x2", nargs=2, type=float, default=STARTS[1], metavar=("THETA", "OMEGA")
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    e = Certificate(args.M, args.gamma)
    starts = [args.x1, args.x2]
    if not (
        1 <= args.steps
        and args.steps % e.M == 0
        and args.samples >= 2
        and args.iterations > 0
        and np.all(e.V(starts) <= C)
        and np.all(np.isfinite(starts))
    ):
        p.error(
            "Require starts in Omega_c, 2+ samples, positive iterations and a positive reporting horizon divisible by M"
        )
    if gym.__version__ != "1.2.2":
        p.error("This audited study uses gymnasium==1.2.2")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = make_env(args.steps)
    try:
        data = calibration(e, env, rng, 64, 0.001)
        hold = calibration(e, env, rng, 32, 0.0)
        hold_z, hold_y = hold.z, hold.y
        samples = np.vstack([np.zeros(2), sample_states(rng, C, args.samples - 1)])
        fitted = data.fit(A0)

        def rmse(z, y):
            return np.sqrt(np.mean((step(z[:, :2], z[:, 2], fitted) - y) ** 2, axis=0))

        setup = dict(
            offline_z=data.z,
            offline_y=data.y,
            offline_nu=data.nu,
            train_rmse=rmse(data.z, data.y),
            holdout_rmse=rmse(hold_z, hold_y),
            M=e.M,
            gamma=e.gamma,
            samples=samples,
            starts=starts,
            seed=args.seed,
            steps=args.steps,
            iterations=args.iterations,
            a0=data.fit(A0),
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            gym=gym.__version__,
            machine=platform.machine(),
            Delta0=e.Delta0,
            a=e.a,
            gravity=GRAVITY,
            torque_limit=UMAX,
            T=T,
            mass=env.unwrapped.m,
            length=env.unwrapped.l,
            cap=e.cap,
        )
        result = dict(setup=setup, fit={}, runs=[])
        for family in FAMILIES:
            value, history = train(e, samples, A0, family, args.iterations)
            result["fit"][family] = history
            for alg in (3, 4):
                for i, start in enumerate(starts, start=1):
                    run = rollout(e, env, start, data, value, alg, args.steps // e.M)
                    result["runs"].append(dict(alg=alg, family=family, start=i, **run))
                    print(
                        f"{family} A{alg} case {i}: hit={run['hit']}, executed cost={run['J'][-1]:.2f}",
                        flush=True,
                    )
        path = args.out / "gym_pendulum.json"
        path.write_text(json.dumps(result, default=json_default, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
