"""Replay the numerical input blocks and produce the four Section VI-style figures."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from .certified_control import Approximation
from .certified_figures import COLORS
from .gym_pendulum_model import (
    A0,
    C,
    R,
    H,
    GRAVITY,
    T,
    UMAX,
    make_env,
    Certificate,
    Observations,
    step,
)

FAMILIES = ("poly", "pwa", "relu")
LABELS = ("POLY", "PWA", "ReLU")


def cost(e, X, U, W):
    return float(np.sum(e.V(X[:-1])) + 0.1 * np.dot(U, U) + e.gamma * W(X[-1]))


def verify_block(e, x, commands, a, mode):
    u = np.array(commands)
    if np.max(abs(u)) > e.umax or not np.array_equal(
        u.astype(np.float32).astype(float), u
    ):
        raise ValueError("An applied command is outside the numerical action space")
    if min(e.margins(x, u, a, mode == 4, mode == 1)) < 0:
        raise ValueError("Block fails the prescribed admissibility test")
    return e.predict(x, u, a)


def audit(e, result):
    s = result["setup"]
    if (
        s.get("gravity"),
        s.get("torque_limit"),
        s.get("T"),
        s.get("mass"),
        s.get("length"),
    ) != (GRAVITY, UMAX, T, 1.0, 1.0):
        raise ValueError(
            "Record and simulator must use the same Earth-gravity actuator variant"
        )
    env = make_env(s["steps"])
    fits = {}
    try:
        # Reconstruct each offline Algorithm 1 target from its true-model torque sequence.
        for f, history in result["fit"].items():
            W = Approximation(e, "zero")
            for h in history:
                for x, u0, u, target in zip(
                    np.array(s["samples"]),
                    h["initial_actions"],
                    h["actions"],
                    h["targets"],
                    strict=True,
                ):
                    X0 = verify_block(e, x, u0, A0, 1)
                    X = verify_block(e, x, u, A0, 1)
                    q = cost(e, X, u, W)
                    np.testing.assert_allclose(q, target, atol=1e-10, rtol=1e-12)
                    if q > cost(e, X0, u0, W) + 1e-10:
                        raise ValueError(
                            "Offline target fails the objective acceptance test"
                        )
                W = Approximation(e, f, np.array(h["weights"]))
            fits[f] = W
        for r in result["runs"]:
            alg = r["alg"]
            data = Observations(s["offline_z"], s["offline_y"], s["offline_nu"])
            e.data = data
            a = data.fit(A0)
            x = np.array(r["x"])
            u = np.array(r["u"])
            env.reset(seed=0)
            env.unwrapped.state = np.array(s["starts"][r["start"] - 1], dtype=float)
            np.testing.assert_array_equal(env.unwrapped.state, x[0])
            if len(u) != len(r["logs"]) * e.M or len(x) != len(u) + 1:
                raise ValueError("Incomplete recorded block")
            for i, b in enumerate(r["logs"]):
                k = i * e.M
                if alg == 4:
                    a = data.fit(a)
                np.testing.assert_allclose(a, b["a"], atol=1e-12, rtol=0)
                block = u[k : k + e.M]
                X0 = verify_block(e, x[k], b["u0"], a, alg)
                X = verify_block(e, x[k], block, a, alg)
                err = e.radii(X, block, a, alg == 4)
                np.testing.assert_allclose(X, b["pred"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(err, b["err"], atol=1e-12, rtol=0)
                W = fits[r["family"]]
                q0, q = cost(e, X0, b["u0"], W), cost(e, X, block, W)
                np.testing.assert_allclose(
                    [q0, q], [b["q0"], b["q"]], rtol=1e-12, atol=1e-12
                )
                if q > q0 + 1e-12:
                    raise ValueError("Block fails the objective acceptance test")
                for j, command in enumerate(block):
                    _, _, ended, timeout, _ = env.step(
                        np.array([command], dtype=np.float32)
                    )
                    if float(env.unwrapped.last_u) != command:
                        raise ValueError("Simulator clipped an applied torque")
                    np.testing.assert_allclose(
                        env.unwrapped.state, x[k + j + 1], atol=1e-12, rtol=0
                    )
                    if ended or timeout != (k + j + 1 == s["steps"]):
                        raise ValueError("Unexpected episode termination")
                true = x[k : k + e.M + 1]
                if (
                    np.any(np.linalg.norm(true - X, axis=1) > err + 1e-12)
                    or np.max(e.V(true)) > R
                    or e.V(true[-1]) > C
                    or e.V(true[-1]) > max(e.tilde * e.V(true[0]), e.a)
                ):
                    raise ValueError("Executed states fail the certificate")
                np.testing.assert_allclose(
                    true[1:] - step(true[:-1], block, a), b["residual"], atol=1e-12
                )
                if alg == 4:
                    data.append(np.column_stack((true[:-1], block)), true[1:], 0.001)
            J = np.r_[
                0,
                np.cumsum(
                    e.gamma ** (np.arange(len(u)) // e.M) * (e.V(x[:-1]) + 0.1 * u**2)
                ),
            ]
            np.testing.assert_allclose(J, r["J"], rtol=1e-12, atol=1e-12)
            hit = np.flatnonzero(np.all(np.abs(x[:: e.M]) <= [0.001, 0.01], axis=1))
            if (int(hit[0]) if hit.size else None) != r["hit"]:
                raise ValueError("Incorrect first block to the reporting tolerance")
    finally:
        env.close()


def save(fig, path):
    for ax in fig.axes:
        ax.grid(alpha=0.2, linewidth=0.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figures(e, result, out):
    runs = {(r["alg"], r["family"], r["start"]): r for r in result["runs"]}
    ref = runs[4, "poly", 1]
    fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
    phi = np.linspace(0, 2 * np.pi, 601)
    circle = np.array([np.cos(phi), np.sin(phi)])
    for level, style, label in [
        (R, "--", r"$\mathcal{D}$"),
        (C, ":", r"$\Omega_{16}$"),
    ]:
        ax.plot(
            *np.linalg.solve(H, np.sqrt(level) * circle),
            style,
            color=".42",
            lw=0.9,
            label=label,
        )
    for i in (1, 2):
        X = np.array(runs[4, "poly", i]["x"])
        ax.plot(*X.T, color=COLORS[i - 1], label=rf"$\xi_{i}$")
        ax.plot(*X[0], "o", color=COLORS[i - 1], ms=3)
    ax.plot(0, 0, "k*", ms=6, label="Origin")
    ax.set(xlabel=r"$\theta$ [rad]", ylabel=r"$\omega$ [rad/s]")
    ax.legend(ncol=2)
    save(fig, out / "gym_sets.pdf")

    X = np.array(ref["x"])
    k = np.arange(len(X))
    V = e.V(X)
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 5.1), layout="constrained")
    ax = axes.ravel()
    ax[0].plot(k, X[:, 0], color=COLORS[0])
    ax[1].plot(k, X[:, 1], color=COLORS[1])
    if len(ref["u"]):
        ax[2].stairs(ref["u"], k, baseline=None, color=COLORS[0])
    for limit in (-e.umax, e.umax):
        ax[2].axhline(limit, color=".55", linestyle="--", linewidth=0.7)
    ax[3].plot(k, np.floor(100 * V + 0.5) / 100, color=COLORS[0])
    ax[4].plot(k, ref["J"], color=COLORS[2])
    for f, label, col in zip(FAMILIES, LABELS, COLORS[:3], strict=True):
        vals = e.V(np.array(runs[4, f, 1]["x"])[:: e.M])
        ax[5].plot(
            e.M * np.arange(len(vals)),
            np.floor(100 * vals + 0.5) / 100,
            label=label,
            color=col,
        )
    for panel in (ax[3], ax[5]):
        panel.set_yscale("symlog", linthresh=0.01)
        panel.set_yticks([0.0, 0.01, 0.1, 1.0, 10.0])
        panel.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax[5].legend()
    for a, title in zip(
        ax,
        [
            r"$\theta$ [rad]",
            r"$\omega$ [rad/s]",
            "Torque [N m]",
            "$V(x(k))$",
            "Accumulated block-discounted cost",
            "$V(x(iM))$",
        ],
        strict=True,
    ):
        a.set(ylabel=title, xlabel="Plant sample $k$")
        a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    save(fig, out / "gym_sequences.pdf")

    fig = plt.figure(figsize=(7.1, 2.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1])
    loss = fig.add_subplot(gs[:, 0])
    for f, label, col in zip(FAMILIES, LABELS, COLORS[:3], strict=True):
        h = result["fit"][f]
        idx = np.arange(len(h)) + 1
        for key, style in [("before", "--"), ("after", "-o")]:
            loss.semilogy(
                idx,
                [v[key] if v[key] > 0 else np.nan for v in h],
                style,
                color=col,
                ms=3,
                label=label if key == "after" else None,
            )
    loss.set(
        xlabel="Value-iteration index $i$", ylabel="Sum of squared fitting residuals"
    )
    loss.xaxis.set_major_locator(MaxNLocator(integer=True))
    loss.legend(ncol=3)
    for j, title in enumerate(["Angle RMSE [mrad]", "Speed RMSE [mrad/s]"]):
        a = fig.add_subplot(gs[j, 1])
        rmse = [
            1000 * np.sqrt(np.mean(np.asarray(b["residual"])[:, j] ** 2))
            for b in ref["logs"]
        ]
        a.plot(np.arange(len(rmse)), rmse, color=COLORS[j])
        a.set(xlabel="Block index $i$", ylabel=title)
        a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    save(fig, out / "gym_learning.pdf")

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    for alg, offset, col in [(3, -0.18, COLORS[0]), (4, 0.18, COLORS[1])]:
        pair = [runs[alg, f, 1] for f in FAMILIES]
        pos = np.arange(3) + offset
        left.bar(
            pos, [r["J"][-1] for r in pair], 0.34, color=col, label=f"Algorithm {alg}"
        )
        hits = [r["hit"] if r["hit"] is not None else np.nan for r in pair]
        right.bar(pos, hits, 0.34, color=col, label=f"Algorithm {alg}")
        for px, hit in zip(pos, hits):
            if np.isnan(hit):
                right.text(px, 0, "n.r.", rotation=90, ha="center", va="bottom")
    left.set_ylabel("Finite executed cost")
    right.set_ylabel("Complete blocks to tolerance")
    for a in [left, right]:
        a.set_xticks(np.arange(3), LABELS)
        a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    save(fig, out / "gym_comparison.pdf")


def tables(result):
    print(
        "Family, final loss before/after, total regression and maximum target solve (ms)"
    )
    for f, h in result["fit"].items():
        print(
            f"{dict(zip(FAMILIES, LABELS))[f]} & {h[-1]['before']:.2f} & {h[-1]['after']:.2f} & "
            f"{1000 * sum(v['reg_s'] for v in h):.2f} & {1000 * max(max(v['target_s']) for v in h):.2f} "
            + r"\\"
        )
    print(
        "Algorithm, family, blocks to first hit 1/2, cost from case 1, inner/ready/complete mean and maximum (ms)"
    )
    for alg in (3, 4):
        for f, label in zip(FAMILIES, LABELS):
            pair = sorted(
                (r for r in result["runs"] if r["alg"] == alg and r["family"] == f),
                key=lambda r: r["start"],
            )
            blocks = pair[0]["logs"] + pair[1]["logs"]
            vals = [
                str(alg),
                label,
                "/".join("n.r." if r["hit"] is None else str(r["hit"]) for r in pair),
                f"{pair[0]['J'][-1]:.2f}",
            ]
            for key in ["inner_s", "ready_s", "complete_s"]:
                v = 1000 * np.array([b[key] for b in blocks])
                vals.append(f"{v.mean():.2f}/{v.max():.2f}" if v.size else "--")
            print(" & ".join(vals) + " " + r"\\")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.data.read_text())
    e = Certificate(result["setup"]["M"], result["setup"]["gamma"])
    audit(e, result)
    args.figures.mkdir(parents=True, exist_ok=True)
    figures(e, result, args.figures)
    tables(result)


if __name__ == "__main__":
    main()
