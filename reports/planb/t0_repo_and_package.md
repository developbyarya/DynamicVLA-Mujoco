# Plan B T0 — Repo and Package Report

- **Status**: **PASSED** (local CPU-only verification, zero GPU required)
- **Date**: 2026-12-08
- **Existing assets untouched**: `sim.py`, `pol_env.py`, `pol_proxy.py`, `depth_corruption.py`, `record.py` were not modified.

## 1. `polgrasp/` Python Package

All durable orchestration logic lives inside `polgrasp/` so Colab notebooks stay thin wrappers and the exact same functions run as plain scripts on Vast.ai or any rented GPU:

| Module | Responsibility |
| --- | --- |
| `polgrasp/__init__.py` | Public exports and package version (`0.1.0`) |
| `polgrasp/manifest.py` | Atomic JSON writes (`tempfile` + `fsync` + `os.replace`), Plan B state machine (`pending -> training -> trained -> evaluating -> done`, `any -> failed`), disconnect recovery (`training -> pending`, `evaluating -> trained`), `done`-completeness gate, seed-major grid builder, and frozen-config drift checker |
| `polgrasp/env_record.py` | Shared session setup (`nvidia-smi`, Python >= 3.12 check, driver vs CUDA 13/`cu126` PyTorch check, `MUJOCO_GL=egl` with `osmesa` fallback, `lerobot-train --help` + `modeling_act.py` inspection -> `env/cli_flags.md`, `env/<timestamp>.json`, `env/requirements.lock`, idempotent dataset archive extraction) |
| `polgrasp/data.py` | Wraps `train/condition_views.py` (`S`, `C1`..`C5`), enforces Rule 5 (`NO_COLOR_AUG_KEYS` guard), verifies inventory & pose-seed split isolation, builds lightweight LeRobot v3 condition views (symlinks for C1–C4, 15-D oracle state for S, pose-seed-shuffled `polar_pol` pointers for C5), and packs single Drive archive |
| `polgrasp/train.py` | Launches `lerobot-train` via `subprocess.Popen` (never in-kernel), tees logs to Drive, prunes checkpoints to last 2 + final, checks optimizer/scheduler resume support before resuming, enforces `max_hours` budget & Rule 4 config diff |
| `polgrasp/eval.py` | Resumable closed-loop MuJoCo evaluation on `PolSimEnv`, appends + `fsync`s 1 JSONL line per rollout immediately (`run_id, pose_id, mesh, material, success, grasp_attempt, steps_to_success, failure_type, rollout_seed`), skips completed rollouts on restart |
| `polgrasp/pilot.py` | T3 smoke tests + `01_pilot` Steps 1–4 (speed/VRAM projection, Oracle Gate S, C1/C2 setting sweep on validation poses only, Perception Gate, `pilot/report.md` stop gate, T5 freeze helper) |
| `polgrasp/report.py` | `04_report` pooled & per-seed bootstrap 95% CIs, paired per-pose deltas (`C3-C1`, `C4-C2`, `C5-C3`), seed-spread & matte/C5 artifact warnings, failure breakdown, matplotlib plots, outcome rubric, deviations list |

## 2. Thin-Wrapper Colab Notebooks (`notebooks/`)

Generated deterministically via `tools/generate_planb_notebooks.py` with a **byte-for-byte identical Setup Cell (Cell 1)** across all five notebooks:

- `notebooks/00_setup.ipynb` (GPU)
- `notebooks/01_pilot.ipynb` (GPU — stops at T4 gate)
- `notebooks/02_train.ipynb` (GPU — seed-major resumable loop)
- `notebooks/03_eval.ipynb` (GPU — separate resumable evaluator)
- `notebooks/04_report.ipynb` (CPU-only — tables, CIs, plots)

## 3. Local Unit Test Verification (`tests/test_polgrasp_planb.py`)

Command: `python tests/test_polgrasp_planb.py -v`

- **10 / 10 tests PASSED** in `2.84 s` (CPU-only):
  - Atomic manifest writes (zero leftover `.tmp` files) and Gate -> Seed 0 -> Seed 1 -> Seed 2 ordering
  - State machine transitions and `done`-completeness gate enforcement
  - Interrupted-run disconnect recovery preserving `steps_done`/`last_ckpt` and `rollouts_done`/`result_file`
  - Frozen-config drift detection (Rule 4)
  - C5 pose-seed-shuffled `polar_pol` (`donor_seed != sample_seed`), Oracle S `object_pose` isolation, and Rule 5 color-jitter guard
  - Single-archive pack & idempotent extract
  - Resumable eval JSONL schema & truncated trailing-line tolerance
  - Driver version vs `cu126` PyTorch wheel advice
  - End-to-end synthetic `04_report` bootstrap & plot generation
  - Identical Cell 1 verification across all five `.ipynb` notebooks

## 4. Deviations & Blockers for T1

- **Deviations**: None.
- **Next step (T1 Dataset Archive)**: Waiting for the active T9 production data collection (`600` episodes on remote GPU, currently ~50%+ complete, ETA ~18:00 WIB) to finalize `data/lerobot_pol/` and `data/labels/`. Once T9 finishes, T1 will verify the 600-episode inventory with `LeRobotDataset` and pack `polarimetric_grasp_dataset.tar` directly to Google Drive (`drive:mujoco_pol/prod/`).
