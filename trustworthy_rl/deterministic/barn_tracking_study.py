"""Run BARN reference-tracking experiments and save measured trajectories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .barn_tracking_control import block, train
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
    M,
    SPEED,
    T,
    Measurements,
    World,
    clearance,
    interval_errors,
)


def simulate(world, weights, mode, initial_error, initial_heading):
    z = world.coords(initial_error, world.length)
    if world.value(z) > C:
        raise ValueError(f"Initial state outside Omega in world {world.number}")
    sensor = Measurements(world)
    model = sensor.fit() if mode != 1 else GAIN
    zlog, unicycle = [z.tolist()], [(z[:2] + GOAL).tolist()]
    cmds, blocks, headings, speeds = [], [], [], []
    total = 0.0
    heading = initial_heading
    count = int(np.ceil(world.length / (world.h * M))) + 2
    for i in range(count):
        clock = perf_counter()
        if mode == 4:
            model = sensor.fit()
            if not LOW <= model <= HIGH:
                raise ArithmeticError("Model acceptance")
        begin = perf_counter()
        u, pred, errors, obj, gap = block(world, z, model, weights, mode, sensor)
        ready = perf_counter()
        residuals = []
        for j, cmd in enumerate(u):
            new = world.advance(z, cmd, GAIN)
            total += GAMMA**i * (world.value(z) + EFFORT * np.abs(cmd).sum())
            resid = np.linalg.norm(new - world.advance(z, cmd, model))
            residuals.append(float(resid))
            if (
                np.linalg.norm(new - pred[j + 1]) > errors[j] + 2e-8
                or world.value(new) > DOMAIN + 2e-8
            ):
                raise ArithmeticError("Plant successor outside certificate")
            if mode == 4:
                # A bounded, deterministic error affects identification outputs only.
                angle = 0.73 * (len(cmds) + 1)
                noise = 0.00010 * np.array([np.cos(angle), np.sin(angle), 0])
                sensor.rows.append((np.r_[z, cmd], new + noise, 0.00010))
            if np.linalg.norm(cmd) > 1e-12:
                heading = np.arctan2(cmd[1], cmd[0])
            speed = abs(model) * np.linalg.norm(cmd)
            unicycle.append(
                (unicycle[-1] + T * speed * np.array([np.cos(heading), np.sin(heading)])).tolist()
            )
            speeds.append(float(speed))
            headings.append(float(heading))
            z = new
            cmds.append(cmd.tolist())
            zlog.append(z.tolist())
        if world.value(z) > C + 2e-8:
            raise ArithmeticError("Block endpoint outside Omega")
        blocks.append(
            dict(
                gain=model,
                predicted=pred.tolist(),
                radii=errors,
                residual=residuals,
                objective=obj,
                gap=gap,
                milliseconds=1000
                * np.array([ready - begin, ready - clock, perf_counter() - clock]),
            )
        )
    zlog = np.array(zlog)
    positions = zlog[:, :2] + GOAL
    refs = np.array([world.reference(s) for s in zlog[:, 2]])
    uc = np.array(unicycle)
    err = np.linalg.norm(positions - refs, axis=1)
    drift = np.max(np.linalg.norm(uc - positions, axis=1))
    # Bound over the entire interval, including corners between plant samples.
    if drift >= world.gap:
        raise ArithmeticError("Unicycle translation exceeds certified clearance margin")
    stats = dict(
        cost=total,
        peak_error=float(err.max()),
        rms=float(np.sqrt(np.mean(err**2))),
        continuous_peak=float(interval_errors(world, zlog, positions).max()),
        terminal=float(err[-1]),
        clearance=clearance(positions, world.obstacles) - BODY,
        unicycle_clearance=clearance(uc, world.obstacles) - BODY,
        drift=float(drift),
        max_gap=max(b["gap"] for b in blocks),
    )
    return dict(
        algorithm=mode,
        states=zlog,
        unicycle=uc,
        controls=cmds,
        blocks=blocks,
        heading=headings,
        speed=speeds,
        stats=stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worlds", type=int, nargs="+", default=[5, 34, 53], choices=[5, 34, 53]
    )
    parser.add_argument("--speed", type=float, default=SPEED)
    parser.add_argument(
        "--initial-error", nargs=2, type=float, default=[0.012, -0.015], metavar=("EX", "EY")
    )
    parser.add_argument("--heading", type=float, default=np.pi / 2)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for n in args.worlds:
        w = World(n, args.data, args.speed)
        weights, fits = train(w, args.samples, args.iterations, args.seed + n)
        runs = [
            simulate(w, weights, a, np.array(args.initial_error), args.heading) for a in (1, 3, 4)
        ]
        result = dict(
            world=n,
            speed=args.speed,
            seed=args.seed,
            train=fits,
            runs=runs,
            certificate=dict(
                delta=w.delta,
                drop=w.drop,
                L_V=w.lv,
                tube=w.tube,
                margin=w.gap,
                clearance_method=w.clearance_method,
                reference_clearance=w.reference_clearance,
            ),
        )
        path = args.out / f"world_{n}.json"
        path.write_text(
            json.dumps(result, default=lambda x: x.tolist(), separators=(",", ":")) + "\n"
        )
        print(n, [(r["algorithm"], r["stats"]) for r in runs], flush=True)


if __name__ == "__main__":
    main()
