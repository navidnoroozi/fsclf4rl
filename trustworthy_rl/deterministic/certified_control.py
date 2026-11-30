"""Value approximations and numerical block solver for the pendulum study."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .certified_benchmarks import GAMMA

class Approximation:
    def __init__(self, e, family="V", weights=None):
        self.e = e
        self.family = family
        self.weights = weights

    def features(self, x, gradient=False):
        x = np.asarray(x)
        D = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=float)
        D[2:] /= np.sqrt(2)
        D /= self.e.scales
        z = x @ D.T
        if self.family == "poly":
            f = z * z
            derivative = 2 * z[..., None] * D
        else:
            if self.family == "pwa":
                derivative = np.sign(z)[..., None] * D
                z = np.abs(z)
            else:
                derivative = np.broadcast_to(D, z.shape + (2,))
                z = np.concatenate([z, -z], axis=-1)
                derivative = np.concatenate([derivative, -derivative], axis=-2)
            f = np.concatenate(
                [np.maximum(z, 0), np.maximum(z - 0.25, 0), np.maximum(z - 0.5, 0)], axis=-1
            )
            derivative = np.concatenate(
                [derivative * (z > a)[..., None] for a in (0, 0.25, 0.5)], axis=-2
            )
        return (f, derivative) if gradient else f

    def __call__(self, x):
        if self.family == "zero":
            return np.zeros(np.asarray(x).shape[:-1])
        if self.family == "V":
            return self.e.V(x)
        return np.minimum(self.e.cap, np.maximum(0, self.features(x) @ self.weights))

    def grad(self, x):
        if self.family == "zero":
            return np.zeros(2)
        if self.family == "V":
            return self.e.gradV(x)
        f, d = self.features(x, True)
        v = f @ self.weights
        return d.T @ self.weights if 0 < v < self.e.cap else np.zeros(2)

class BlockSolver:
    def __init__(self, e, parameter, W, nested=False, attempts=3, nominal_targets=False):
        self.e = e
        self.parameter = parameter
        self.W = W
        self.nested = nested
        self.attempts = attempts
        self.nominal_targets = nominal_targets

    def objective(self, x, u):
        e = self.e
        U = np.asarray(u).reshape(e.M, e.m)
        X, S = e.predict(x, U, self.parameter, True)
        q = np.sum(e.V(X[:-1])) + 0.1 * np.sum(U * U) + GAMMA * self.W(X[-1])
        dq = (
            np.einsum("ji,jik->k", e.gradV(X[:-1]), S[:-1])
            + 0.2 * u
            + GAMMA * self.W.grad(X[-1]) @ S[-1]
        )
        return float(q), dq

    def solve(self, x, previous=None):
        e = self.e
        start = perf_counter()
        n = e.M * e.m
        c = lambda u: e.constraints(
            x, u, self.parameter, self.nested, nominal_only=self.nominal_targets
        )
        norm = max(float(e.V(x)) * e.M, 1e-8)
        fun = lambda u: self.objective(x, u)[0] / norm
        jac = lambda u: self.objective(x, u)[1] / norm
        rng = np.random.default_rng(2026)
        seeds = [np.zeros(n)]
        if previous is not None:
            seeds.insert(0, np.asarray(previous).ravel())
        seeds += [rng.uniform(-e.umax, e.umax, n) * 0.6 for _ in range(self.attempts - 1)]
        best = None
        feas_s = 0.0
        opt_s = 0.0
        iterations = 0
        for seed in seeds:
            t = perf_counter()
            cons = c(seed)
            if min(cons) < -1e-9:
                z = np.r_[seed, max(0.0, -min(cons)) + 0.001]
                phase = minimize(
                    lambda z: z[-1],
                    z,
                    jac=lambda z: np.r_[np.zeros(n), 1.0],
                    method="SLSQP",
                    bounds=[(-e.umax, e.umax)] * n + [(0, None)],
                    constraints={"type": "ineq", "fun": lambda z: c(z[:-1]) + z[-1]},
                    options={"ftol": 1e-11, "maxiter": 200},
                )
                seed = phase.x[:-1]
                iterations += phase.nit
            feas_s += perf_counter() - t
            if min(c(seed)) < -1e-8:
                continue
            t = perf_counter()
            result = minimize(
                fun,
                seed,
                jac=jac,
                method="SLSQP",
                bounds=[(-e.umax, e.umax)] * n,
                constraints={"type": "ineq", "fun": c},
                options={"ftol": 1e-10, "maxiter": 220},
            )
            opt_s += perf_counter() - t
            iterations += result.nit
            u = result.x if min(c(result.x)) >= -1e-8 and fun(result.x) <= fun(seed) else seed
            q = self.objective(x, u)[0]
            margin = float(min(c(u)))
            if best is None or q < best[0]:
                best = (q, u.copy(), margin, bool(result.success))
            # All input variables remain free. For pendulum, one feasible locally
            # improved result is sufficient; no global-optimality claim is made.
            if not e.si and best is not None:
                break
        if best is None:
            return {"status": "numerical_failure", "seconds": perf_counter() - start, "U": None}
        q, u, margin, ok = best
        return {
            "status": "improved_feasible_solution" if ok else "previous_feasible_solution",
            "seconds": perf_counter() - start,
            "U": u.reshape(e.M, e.m),
            "objective": q,
            "min_constraint": margin,
            "feasibility_s": feas_s,
            "optimization_s": opt_s,
            "iterations": iterations,
        }
