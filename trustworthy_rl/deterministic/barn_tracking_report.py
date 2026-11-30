"""Replay BARN records, generate manuscript figures, and print measured table rows."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
import numpy as np

from .barn_tracking_model import (
    BODY,
    C,
    DATA,
    DOMAIN,
    EFFORT,
    GAMMA,
    GAIN,
    GOAL,
    HIGH,
    LOW,
    LIMIT,
    M,
    T,
    Measurements,
    World,
    clearance,
    interval_errors,
)


def check(valid, message):
    if not valid:
        raise ValueError(f"Replay failed: {message}")


def replay(w, run, weights):
    z = np.asarray(run["states"])
    u = np.asarray(run["controls"])
    uc = np.asarray(run["unicycle"])
    mode = run["algorithm"]
    sensor = Measurements(w)
    cost = 0.0
    check(len(z) == len(u) + 1 == len(uc) and len(run["blocks"]) * M == len(u), "record sizes")
    for i, b in enumerate(run["blocks"]):
        k = i * M
        p = z[k].copy()
        gain = b["gain"]
        expected = GAIN if mode == 1 else sensor.fit()
        check(
            abs(expected - gain) < 1e-12 and w.value(p) <= C + 2e-8, "retained gain or block start"
        )
        records = sensor.arrays()
        local = 0.0
        radius = 0.0
        for j in range(M):
            t = k + j
            a = u[t]
            check(np.max(np.abs(a)) <= LIMIT + 2e-8, "applied input")
            true = w.advance(z[t], a, GAIN)
            check(np.linalg.norm(true - z[t + 1]) < 1e-11, "true successor")
            cost += GAMMA**i * (w.value(z[t]) + EFFORT * np.abs(a).sum())
            local += w.value(p) + EFFORT * np.abs(a).sum()
            if mode == 3:
                radius += T * max(HIGH - gain, gain - LOW) * np.linalg.norm(a)
            if mode == 4:
                radius += sensor.radius(p, a, gain, records)
                angle = 0.73 * (t + 1)
                sensor.rows.append(
                    (
                        np.r_[z[t], a],
                        true + 0.00010 * np.array([np.cos(angle), np.sin(angle), 0]),
                        0.00010,
                    )
                )
            p = w.advance(p, a, gain)
            check(np.linalg.norm(p - b["predicted"][j + 1]) < 1e-10, "model successor")
            check(
                abs(radius - b["radii"][j]) < 1e-10 and np.linalg.norm(true - p) <= radius + 2e-8,
                "prediction error",
            )
            check(w.value(p) + w.lv * radius <= DOMAIN + 2e-8, "prediction ball")
            check(
                j == M - 1 or np.linalg.norm(p) <= 4 * np.linalg.norm(z[k]) + 2e-8,
                "intermediate bound",
            )
            check(np.linalg.norm(uc[t + 1] - uc[t] - T * gain * a) < 1e-10, "unicycle displacement")
        check(w.value(p) <= w.q**M * w.value(z[k]) + 2e-8, "terminal contraction")
        check(abs(local + GAMMA * w.features(p) @ weights - b["objective"]) < 1e-7, "objective")
    check(abs(cost - run["stats"]["cost"]) < 1e-7, "executed cost")
    for path, key in [(z[:, :2] + GOAL, "clearance"), (uc, "unicycle_clearance")]:
        d = clearance(path, w.obstacles) - BODY
        check(d > 0 and abs(d - run["stats"][key]) < 1e-10, "swept footprint")
    check(w.value(z[-1]) <= C + 2e-8, "final endpoint")


def figures(records, directory):
    directory.mkdir(exist_ok=True, parents=True)
    colors = ["#305b9a", "#be6816", "#087a73"]
    layout = {"layout": "constrained", "squeeze": False}
    n = len(records)
    plan, ax = plt.subplots(1, n, figsize=(2.65 * n, 5), **layout)
    time, tr = plt.subplots(3, n, figsize=(3.05 * n, 6), sharex="col", **layout)
    learning, le = plt.subplots(2, n, figsize=(3 * n, 4.0), **layout)
    for col, (w, data) in enumerate(records):
        a = ax[0, col]
        a.add_collection(
            PatchCollection(
                [Circle((x, y), r) for x, y, r in w.obstacles],
                facecolor="#858e94",
                edgecolor="none",
            )
        )
        a.plot(*w.points.T, "--", color="#dc9b2b", lw=2.3, label="Prescribed path")
        run = data["runs"][-1]
        z = np.array(run["states"])
        p = z[:, :2] + GOAL
        a.plot(*p.T, color=colors[2], lw=1, label="Plant center")
        for j in [0, len(z) // 2, len(z) - 1]:
            a.add_patch(
                Circle(np.array(run["unicycle"])[j], BODY, fill=False, color="#6a2865", lw=1)
            )
        a.plot(*w.points[0], "^", color="#252c38", ms=5, label="Start")
        a.plot(*GOAL, "*", color="#6a2865", ms=7, label="Target")
        a.set(
            xlim=(-4.7, 0.2),
            ylim=(-0.25, 13.7),
            aspect="equal",
            xlabel="$x_1$ (m)",
            title=f"World {w.number}",
        )
        if col == 0:
            a.set_ylabel("$x_2$ (m)")
        for rr, color in zip(data["runs"], colors):
            zz = np.array(rr["states"])
            tr[0, col].plot(
                [1000 * np.linalg.norm(w.error(v)) for v in zz],
                color=color,
                label=f"Alg. {rr['algorithm']}",
                lw=1,
            )
        tr[0, col].plot(
            interval_errors(w, z, p) * 1000,
            color="#6a2865",
            ls=":",
            lw=1,
            label="Alg. 4 interval max.",
        )
        tr[0, col].set_title(f"World {w.number}")
        cmd = np.array(run["controls"])
        for j, lbl in enumerate(["$u_1$", "$u_2$"]):
            tr[1, col].step(np.arange(len(cmd)), cmd[:, j], where="post", lw=0.9, label=lbl)
        idx = np.arange(0, len(z), M)
        vv = np.array([w.value(zz) for zz in z])
        tr[2, col].plot(vv, color="#787f84", lw=1, label="True $V$")
        tr[2, col].plot(
            idx[1:],
            w.q**M * vv[idx[:-1]] + w.delta,
            ".",
            color=colors[2],
            ms=2,
            label="Block upper bound",
        )
        tr[2, col].set_xlabel("Plant sample $k$")
        hist = data["train"]["history"]
        for key, style in [("loss_before", "--"), ("loss_after", "-")]:
            le[0, col].semilogy(
                np.arange(1, len(hist) + 1),
                [h[key] for h in hist],
                style,
                marker="o",
                ms=3,
                label=key.split("_")[-1],
            )
        le[0, col].set(title=f"World {w.number}", xlabel="Value iteration")
        gains = np.array([b["gain"] for b in run["blocks"]])
        le[1, col].plot(100 * (gains - 1), color=colors[2], label="Fitted")
        le[1, col].axhline(100 * (GAIN - 1), color="#555", ls="--", lw=1, label="True")
        le[1, col].set_xlabel("Block index $i$")
        for axes in [tr, le]:
            for aa in axes[:, col]:
                aa.grid(alpha=0.22)
    tr[0, 0].set_ylabel("Error (mm)")
    tr[1, 0].set_ylabel("Input (m/s)")
    tr[2, 0].set_ylabel("$V$")
    le[0, 0].set_ylabel("Mean squared loss")
    le[1, 0].set_ylabel("Input gain offset (%)")
    for aa in [ax[0, 0], tr[0, 0], tr[1, 0], tr[2, 0], le[0, 0], le[1, 0]]:
        aa.legend(fontsize=6, loc="best")
    for fig, name in [(plan, "barn_paths"), (time, "barn_tracking"), (learning, "barn_learning")]:
        fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--worlds", nargs="+", type=int, default=[5, 34, 53])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--figures", type=Path, help="Also write the three diagnostic figures here")
    args = parser.parse_args()
    records = []
    for n in args.worlds:
        data = json.loads((args.records / f"world_{n}.json").read_text())
        w = World(n, args.data, data["speed"])
        for r in data["runs"]:
            replay(w, r, np.array(data["train"]["history"][-1]["weights"]))
            s = r["stats"]
            times = np.array([b["milliseconds"] for b in r["blocks"]])
            pairs = " & ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(times.mean(0), times.max(0)))
            print(
                f"{n} & {r['algorithm']} & {len(r['controls'])} & {s['cost']:.2f} & "
                f"{1000 * s['rms']:.2f} & {100 * s['continuous_peak']:.2f} & "
                f"{100 * s['clearance']:.2f} & {pairs}"
            )
        records.append((w, data))
    if args.figures is not None:
        figures(records, args.figures)


if __name__ == "__main__":
    main()
