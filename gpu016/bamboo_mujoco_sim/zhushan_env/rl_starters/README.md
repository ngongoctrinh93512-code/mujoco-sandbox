# Zhushan UAV RL & Imitation Learning Starter Suite (`zhushan_env.rl_starters`)

Zero-extra-dependency, plug-and-play training templates for collaborators building **High-Level Economic/Safety RL** and **Low-Level 10 Hz Behavioral Cloning (BC) + 20 Hz MuJoCo Residual Control** policies on `ZhushanSlingEnv`.

Both scripts run out-of-the-box in the project CPU `.venv` (`/data/bamboo_mujoco_sim/.venv/bin/python`) using **pure NumPy** (`numpy`, `pyarrow`, `gymnasium`, `mujoco` — no PyTorch required, with optional `--engine torch` supported when CPU PyTorch is available).

---

## Directory Layout

```text
zhushan_env/rl_starters/
├── __init__.py                        # Exports TrainedHighLevelPolicy, ResidualControlPolicy, helpers
├── train_highlevel_ppo.py             # High-level Actor-Critic PPO + GAE on reduced -> 3D MuJoCo check
├── train_lowlevel_bc_residual.py      # 10 Hz real-flight BC prior + 20 Hz MuJoCo 4D residual control
├── README.md                          # This guide
├── verification_report.json           # End-to-end verified metrics from gpu016 & worker14
└── artifacts/                         # Saved .npz checkpoints & per-script JSON reports
    ├── highlevel_ppo_T100S_numpy.npz
    ├── highlevel_ppo_report.json
    ├── lowlevel_bc_ridge.npz
    └── lowlevel_bc_residual_report.json
```

---

## 1. High-Level Sortie Planning via PPO (`train_highlevel_ppo.py`)

### What It Does
1. **Stratified 16 / 4 Site Split**: Splits the 20 real FABDEM Zhushan bamboo-mountain scenes (`load_site_manifest()`) by `slope_bin` (`<15°`, `15-25°`, `25-35°`, `>35°`) with fixed `--seed` into **16 training sites** and **4 held-out validation sites (1 per slope tier)**.
2. **Actor-Critic PPO with GAE & Clipping**:
   - State: exact 9D normalized reduced observation from `zhushan_env.spaces.pack_reduced_obs(...)`.
   - Action: 3D continuous box `[continue_logit in [-1,1], payload_ratio in [0,1], speed_ratio in [0,1]]` parameterized by Gaussian actor + `tanh`/`sigmoid` squashing.
   - Default `--engine numpy`: 2-layer Tanh MLP (`9 -> 64 -> 64 -> 3` Actor, `9 -> 64 -> 64 -> 1` Critic) + exact analytic PPO-Clip backprop + global norm clipping + Adam. Optional `--engine torch` exports the identical `.npz` checkpoint format.
3. **Standardized Evaluation (`evaluator.py`) + 500 Hz MuJoCo 3D Verification**:
   - Evaluates epoch-0 (untrained) vs best checkpoint via `TrainedHighLevelPolicy(ze.BasePilotPolicy)` directly inside `zhushan_env.evaluator.evaluate_policy()` on the 4 held-out sites (with `V5BaselinePolicy` and `Heuristic90DoDPolicy` baselines).
   - Zero-shot transfers the saved `.npz` policy into real **500 Hz MuJoCo 3D physics** (`backend="mujoco"`) on 1 held-out site.

### Quickstart Command

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/bamboo_mujoco_sim/.venv/bin/python \
  /data/bamboo_mujoco_sim/zhushan_env/rl_starters/train_highlevel_ppo.py \
  --episodes 800 --engine numpy --airframe T100S --seed 42
```

### Reusing a Trained Checkpoint in `evaluator.py`

```python
import zhushan_env as ze
from zhushan_env.rl_starters import TrainedHighLevelPolicy

policy = TrainedHighLevelPolicy.from_checkpoint(
    "/data/bamboo_mujoco_sim/zhushan_env/rl_starters/artifacts/highlevel_ppo_T100S_numpy.npz"
)
report = ze.evaluate_policy(policy, policy_name="MyPPO", backend="reduced", sites="all", n_workers=4)
print(report["markdown"])
```

---

## 2. Low-Level 10 Hz Expert BC + 20 Hz MuJoCo Residual Control (`train_lowlevel_bc_residual.py`)

### What It Does
1. **Flight-Level Split (Zero Leakage)**: Streams real 10 Hz pilot telemetry from `zhushan_env/expert_10hz/expert_trajectories_10hz.parquet` (2,749 verified flights / 12.59M rows; also auto-resolves alias `expert_10hz_trajectories.parquet`), splitting strictly by `record_id` into train/validation flights.
2. **Rotation-Invariant Supervision Pairs**: Extracts `(local_x_m, local_y_m, relative_height_m, vxy_ms, vup_ms, soc_raw, load_proxy_kg, is_loaded)`, computes 2.0 s local lookahead heading vectors and constructs 10D local-to-target state features predicting 0.5 s lookahead expert velocity commands `(v_along, v_perp, v_up)`.
3. **Fast Pure-NumPy BC Fitting**:
   - `--model ridge` (default): closed-form nonlinear basis Ridge regression (`[x, x^2, tanh(x), 1]`), fits 50 flights (~77k samples) in `< 0.1 s`.
   - `--model mlp`: pure-NumPy 2-layer Tanh MLP + Adam (~1.3 s).
4. **Safe 20 Hz MuJoCo Residual Wrapper (`ResidualControlPolicy(ze.BasePilotPolicy)`)**:
   - Outputs bounded 4D residual actions `[-1, 1]^4 = [dvx, dvy, dvz, anti_swing_gain_scale]`.
   - Enforces strict velocity residual amplitude clipping (`<= 0.25` XY, `<= 0.20` Z), precision-phase gating (zero velocity residual during hooking/lift-off/release/landing), low-clearance vertical floor (`clearance < 8 m => dvz >= 0`), and swing-angle safety tapering (`10° -> 22°`) with adaptive anti-swing gain boost.
   - Runs a full 500 Hz MuJoCo 3D closed-loop sortie stepped at 20 Hz alongside a zero-residual baseline reference.

### Quickstart Command

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/bamboo_mujoco_sim/.venv/bin/python \
  /data/bamboo_mujoco_sim/zhushan_env/rl_starters/train_lowlevel_bc_residual.py \
  --max-flights 50 --model ridge --airframe T100S --max-laps 1
```

*(Pass `--max-flights 0` to train across all 2,749 flights / 12.59M rows.)*

### Reusing `ResidualControlPolicy`

```python
import zhushan_env as ze
from zhushan_env.rl_starters import ResidualControlPolicy, run_mujoco_residual_flight

policy = ResidualControlPolicy.from_checkpoint(
    "/data/bamboo_mujoco_sim/zhushan_env/rl_starters/artifacts/lowlevel_bc_ridge.npz"
)
site = ze.load_site_manifest()[0]
result = run_mujoco_residual_flight(policy, site_spec=site, max_laps=1)
print(result)
```

---

## 3. Verified Reference Results (`gpu016`, `T100S`, `wind=4.0 m/s`)

| Experiment | Metric | Before / Baseline | After / Trained |
|---|---|---:|---:|
| **High-Level PPO (4 Held-Out Sites, `reduced`)** | Mean Profit (RMB) | `-55.66` | **`+27.55`** |
| **High-Level PPO (4 Held-Out Sites, `reduced`)** | Safety Pass Rate | `50.0%` | **`100.0%`** |
| **High-Level PPO (Held-Out `A0009_S0026`, `mujoco` 500 Hz)** | Laps / Swing / Clear / Profit | — | **`5 laps / 14.39° / 13.36 m / +25.89 RMB (PASS)`** |
| **Low-Level BC (50 Flights, 10 Val `record_id`s)** | Val MAE (`v_along`, `v_perp`, `v_up`) | — | **`0.601 / 0.141 / 0.236 m/s` (`R²=0.888 / 0.980`)** |
| **Low-Level BC Residual (`A0058_S0019`, `mujoco` 500 Hz)** | Swing / Clear / Time / Energy | `14.47° / 13.42 m / 101.5 s / 305.1 Wh` | **`14.21° / 13.41 m / 101.3 s / 303.6 Wh (PASS)`** |

> **CPU Hygiene**: Always prefix runs with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` when running parallel workers or on shared compute hosts. Both scripts run strictly on CPU and never touch GPU devices.
