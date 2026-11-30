# Stability-by-Construction Approximate Dynamic Programming

**Finite-step control Lyapunov functions (fs-CLFs) — numerical reproduction package**

Python proof-of-concept accompanying Navid Noroozi, *Stability-by-Construction Approximate Dynamic Programming via Finite-Step Control Lyapunov Functions*. This repository reproduces the two numerical studies in Sections VII and VIII of the manuscript: planar trajectory tracking in the BARN benchmark and large-angle swing-up using Gymnasium Pendulum-v1.

The implementation computes admissible input blocks, fits an approximate value function, and evaluates the known-model and/or uncertain-model controllers using the parameters of the manuscript. The model-update controller estimates the unknown input coefficient or pendulum parameter using bounded-error observations. Numerical feasibility is checked before accepting blocks; these are finite numerical optimization experiments, not claims that a local solver has found a globally optimal solution.

## 1. Repository layout

```text
.
├── README.md
├── LICENSE.md
├── THIRD_PARTY_NOTICES.md
├── pyproject.toml
├── requirements/
│   └── base.txt
└── trustworthy_rl/
    ├── __init__.py
    └── deterministic/
        ├── __init__.py
        ├── barn_tracking_model.py
        ├── barn_tracking_control.py
        ├── barn_tracking_study.py
        ├── barn_tracking_report.py
        ├── gym_pendulum_model.py
        ├── gym_pendulum_study.py
        ├── gym_pendulum_report.py
        ├── certified_benchmarks.py
        ├── certified_control.py
        ├── certified_figures.py
        └── certificates/
            ├── barn_world_5.json
            ├── barn_world_12.json
            ├── barn_world_18.json
            ├── barn_world_22.json
            ├── barn_world_34.json
            └── barn_world_53.json
```

The `certified_*` modules contain the shared discount constant, value-function approximation and block solver, and figure styling used by the pendulum study. The JSON files contain the BARN cylinder geometry, path waypoints, and source checksums. No ROS, Gazebo, MATLAB, commercial optimization solver, pretrained weights, or separate dataset download is required. Generated results and figures are placed under `results/`, which is not part of the source distribution.

## 2. Install and prepare the Python environment

The commands below assume Bash on Linux (Ubuntu or WSL2 on Windows); use the repository root as the working directory. Install Git, Python **3.12** with the `venv` module, and a working pip installation. If Python 3.12 is already installed, you can skip operating-system installation. On Ubuntu 24.04, for example:

```bash
sudo apt update
sudo apt install -y git python3.12 python3.12-venv
```

Download or clone this repository from its GitHub page and enter the directory containing this README. For a ZIP download, extract it first. Then run:

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/base.txt
python -m pip install --no-deps -e .
python -m pip check
```

The dependency versions are those recorded in the original numerical-study guides:

| Package | Version | Purpose |
| --- | --- | --- |
| NumPy | 2.3.5 | Numerical arrays and linear algebra |
| SciPy | 1.17.0 | HiGHS linear programming, SLSQP, nonnegative least squares, root finding |
| Gymnasium | 1.2.2 | Pendulum-v1 simulator |
| Matplotlib | 3.10.8 | PDF figures |
| Pillow | 13.0.0 | Image backend dependency of the plotting environment |

Set the numerical libraries to one thread and use a noninteractive plotting backend, as in the reference run. Run these commands in **each new Bash session** from the repository root after activating `.venv`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
pkg=trustworthy_rl.deterministic
```

Check that the environment can import the simulation modules:

```bash
python -m "$pkg.barn_tracking_study" --help
python -m "$pkg.gym_pendulum_study" --help
python -m "$pkg.barn_tracking_report" --help
python -m "$pkg.gym_pendulum_report" --help
```

Installation requires access to the Python package index; the simulation and report commands use the local source and included geometry thereafter. Do not mix this environment with an unrelated Python/ROS environment.

## 3. Planar trajectory tracking (BARN)

### 3.1 Experiment configuration

The experiment uses the static worlds 5, 34 and 53 of the Benchmark for Autonomous Robot Navigation (BARN). The planar plant is a single integrator with uncertain scalar input coefficient, with true simulator coefficient 1.0408. The initial fitted coefficient is 1.040 and the certified interval is [1.039, 1.041]. The prescribed geometric paths are timed at 0.55 m/s. The sampling period is 0.20 s, the block length is 4, and the discount per block is 0.95. The initial position error is (0.012, -0.015) m. The enclosing robot disk has radius 0.334 m; obstacle cylinder radii are 0.075 m.

For each world the code fits a nonnegative weighted absolute-value feature approximation using 32 training states (the origin and 31 further states) and four fitted iterations. It then executes Algorithms 1 (known dynamics), 3 (fixed approximate model) and 4 (data-driven model updates), giving nine runs in total. The true map is also used to generate the offline value-fitting targets. The reference seed is 2026; the sampling seed for each world is 2026 plus its world number.

### 3.2 Run the experiments from scratch

```bash
out=results/barn_tracking
python -m "$pkg.barn_tracking_study" \
  --worlds 5 34 53 --speed 0.55 \
  --initial-error 0.012 -0.015 --heading 1.5707963267948966 \
  --samples 32 --iterations 4 --seed 2026 --out "$out"
```

The command writes `world_5.json`, `world_34.json`, and `world_53.json` in `results/barn_tracking/`. Each record contains fitted coefficients, targets, fitting losses, uncertainty and feasibility checks, measured trajectories, input sequences, costs, and elapsed times. The recorded ideal-heading unicycle reconstruction is not a simulation of finite-turn-rate or delayed hardware.

### 3.3 Replay, audit, and generate figures and table rows

```bash
python -m "$pkg.barn_tracking_report" \
  --records "$out" --worlds 5 34 53 --figures "$out/figures" \
  | tee "$out/table_rows.txt"
```

The report replays the applied controls and checks the predicted and true state updates, the model used at each block, prediction-ball inclusion, the intermediate and terminal conditions, the executed cost, and swept robot-disk separation from obstacles. It writes:

- `results/barn_tracking/figures/barn_paths.pdf` — geometric paths and robot trajectories;
- `results/barn_tracking/figures/barn_tracking.pdf` — tracking errors, inputs, and Lyapunov trajectories;
- `results/barn_tracking/figures/barn_learning.pdf` — fitting losses and estimated input coefficient;
- `results/barn_tracking/table_rows.txt` — rows for the BARN results table, in world and algorithm order.

The minimum robot–obstacle separation is the minimum over the continuous piecewise-linear executed plant path of the center-to-obstacle-center distance minus both radii. It is not simply a sampled center distance.

### 3.4 Reference values (manuscript)

| World | Algorithm | Applied samples | Executed cost | RMS error (mm) | Peak error (cm) | Min. separation (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 116 | 317.91 | 1.78 | 4.69 | 49.10 |
| 5 | 3 | 116 | 319.10 | 1.79 | 4.69 | 49.10 |
| 5 | 4 | 116 | 318.07 | 1.78 | 4.69 | 49.10 |
| 34 | 1 | 108 | 280.68 | 1.84 | 3.35 | 19.72 |
| 34 | 3 | 108 | 281.83 | 1.85 | 3.34 | 19.72 |
| 34 | 4 | 108 | 280.83 | 1.84 | 3.35 | 19.72 |
| 53 | 1 | 108 | 271.87 | 1.84 | 2.23 | 18.69 |
| 53 | 3 | 108 | 273.04 | 1.85 | 2.22 | 18.69 |
| 53 | 4 | 108 | 272.03 | 1.84 | 2.23 | 18.69 |

The fourth-iteration uniform residual bounds in world order are approximately 187.23, 181.92, and 179.46. The runs stop fitting at the iteration limit. Numerical times are intentionally not used as reproducibility targets: they vary by processor, library build and other running processes.

## 4. Large-angle pendulum swing-up

### 4.1 Experiment configuration

The simulator is **Gymnasium 1.2.2 Pendulum-v1**, modified to use Earth gravity 9.81 m/s² and an actuator torque bound of ±5.50 N·m (both the action space and internal clipping limit are changed). Mass and length are 1 kg and 1 m, the sampling period is 0.05 s, the speed clipping limit is 8 rad/s, and the block length is 4. This is not the unmodified default torque-limited Gymnasium task.

The two initial states, in (rad, rad/s), are (2.75, 0) and (-1.60, 0.65). The discount factor is 0.95 per block. The experiment collects 64 offline calibration transitions and 32 separate validation observations, then performs four fitted value iterations with 24 sample states including the origin for each of the polynomial, continuous piecewise-affine and ReLU-feature approximations. The program performs both Algorithm 3 (fixed approximate model) and Algorithm 4 (updated model) from both initial states: twelve closed-loop runs. The value-function fits use nonnegative least squares. The controller checks the actual float32 actuator commands and associated admissibility conditions before execution.

### 4.2 Run the experiments from scratch

```bash
out=results/gym_pendulum_earth
python -m "$pkg.gym_pendulum_study" \
  --x1 2.75 0.00 --x2 -1.60 0.65 \
  --M 4 --gamma 0.95 --samples 24 --iterations 4 \
  --seed 2026 --steps 400 --out "$out"
```

`--steps 400` is the maximum number of plant samples, not blocks. It extends the standard Gymnasium time limit, so the longer polynomial runs can reach the stopping condition. Each run stops at the first qualifying block boundary, where |theta| ≤ 0.001 rad and |omega| ≤ 0.01 rad/s, or at the specified sample limit. The limit must be divisible by `M`. The driver requires Gymnasium version 1.2.2.

The program writes `results/gym_pendulum_earth/gym_pendulum.json`, containing the calibration and validation information, fitting histories, input blocks, measured states, prediction radii, residuals, executed costs, stopping indices and timing measurements.

### 4.3 Replay, audit, and generate figures and table rows

```bash
python -m "$pkg.gym_pendulum_report" \
  --data "$out/gym_pendulum.json" --figures "$out/figures" \
  | tee "$out/table_rows.txt"
```

The report checks the applied inputs, state transitions, fitted models, block acceptances, prediction errors and executed costs. The output directory contains `gym_sets.pdf`, `gym_sequences.pdf` and `gym_learning.pdf` (the three manuscript figures), plus the additional comparison plot `gym_comparison.pdf` generated by the same report. The table output contains the fourth-iteration fitting-loss rows and the closed-loop timing and cost rows.

### 4.4 Reference values (manuscript)

| Algorithm | Value family | Blocks to tolerance, case 1 / case 2 | Executed cost, case 1 |
| ---: | --- | --- | ---: |
| 3 | POLY | 89 / 83 | 234.20 |
| 3 | PWA | 42 / 31 | 312.21 |
| 3 | ReLU | 38 / 34 | 234.25 |
| 4 | POLY | 89 / 83 | 234.35 |
| 4 | PWA | 42 / 31 | 314.08 |
| 4 | ReLU | 38 / 35 | 234.30 |

The final fitting losses (before / after fitting) are 5429.83 / 1909.76, 7677.62 / 1006.81 and 6103.29 / 595.82 for POLY, PWA and ReLU, respectively. The corresponding fourth-iteration residual upper bounds are approximately 579.70, 406.89 and 722.35. As in the manuscript, the fit stops at the iteration limit. The reference runs contain 2,540 applied torques in 635 complete blocks. The actual elapsed times and numerical solver results can vary across platforms; the replay checks must still pass.

## 5. Certificate and geometry checks

The study constructors check the sufficient conditions used for the chosen parameters. To instantiate the published settings without running all trajectories:

```bash
python - <<'PY'
from trustworthy_rl.deterministic.barn_tracking_model import World
from trustworthy_rl.deterministic.gym_pendulum_model import Certificate
for world in (5, 34, 53):
    w = World(world)
    print(f'BARN {world}: model-error increment={w.delta:.6f}, '
          f'contraction margin={w.drop:.6f}, separation bound={w.gap:.6f} m')
e = Certificate(M=4, gamma=0.95)
print(f'Pendulum: Delta0={e.Delta0:.6f}, c-rho(c)={16*(1-e.rate):.6f}')
PY
```

The checks and replay complement the analytical results in the paper. They do not constitute a new global optimality proof or certification of arbitrary other parameters or physical robot dynamics.

## 6. Reproducibility and troubleshooting

- Always run commands from the repository root, with the virtual environment active and the `pkg` variable set as in Section 2. Use a new output directory to avoid overwriting an earlier run.
- If `ModuleNotFoundError` occurs, run `python -m pip install --no-deps -e .` again and check `which python`. If the Gymnasium version check fails, reinstall the pinned version in the virtual environment.
- If the installation fails because a pinned wheel is unavailable for your platform, use a Python 3.12 Linux/WSL2 environment. If you substitute dependency versions, record the differences and verify all replay checks before comparing results with the manuscript.
- No display is needed. The report uses Matplotlib's Agg backend; keep `MPLBACKEND=Agg` set for headless execution.
- An infeasible block, failed certificate or replay exception is an error to investigate, not an instruction to weaken the tolerances. The constraints and verification tolerances are part of the numerical experiments.
- `n.r.` in a pendulum table means that the prescribed tolerance was not reached within the chosen reporting horizon. Use the published settings before experimenting with custom parameters.
- The reference environment recorded in the pendulum guide was Python 3.12.14 on an AMD EPYC 9V74 host with one BLAS thread. Record `python --version`, `python -m pip freeze`, and hardware information when reporting timings. Rounding in the tables is for display only.

## 7. Data provenance and citation

The BARN geometry and paths are derived from the [BARN dataset](https://www.cs.utexas.edu/~xiao/BARN/BARN.html) and the [pinned BARN Challenge release](https://github.com/Daffan/the-barn-challenge/tree/bf5a226f6088ec96bf0d2dbee3253a8ea6119b83). The three included JSONs store the original scene and path SHA-256 checksums. Paths were converted to metres using the challenge coordinate convention and augmented with the released start and goal. Only consecutive duplicate points were removed. The timing law is part of this study.

The original BARN publication is D. Perille, A. Truong, X. Xiao and P. Stone, “Benchmarking Metric Ground Navigation,” IEEE International Symposium on Safety, Security, and Rescue Robotics (SSRR), 2020. See the [Gymnasium Pendulum-v1 documentation](https://gymnasium.farama.org/environments/classic_control/pendulum/) for the simulator used in the modified pendulum experiment.

If you use this implementation, please cite the accompanying manuscript, *Stability-by-Construction Approximate Dynamic Programming via Finite-Step Control Lyapunov Functions*, by Navid Noroozi, as well as the applicable benchmark publications. See `LICENSE.md` for the software license and `THIRD_PARTY_NOTICES.md` for the BARN source attribution.
