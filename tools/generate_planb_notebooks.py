#!/usr/bin/env python3
"""Generate the five Plan B Colab notebooks as thin wrappers around `polgrasp`.

Guarantees that Cell 1 (the Colab Setup Cell) is byte-for-byte identical across
all five notebooks (`00_setup.ipynb` .. `04_report.ipynb`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Identical Setup Cell placed at the top of every Plan B notebook (Design Rule 1 & Notebook Layout)
SHARED_SETUP_CELL = """\
# === Plan B Shared Setup Cell (identical across 00_setup .. 04_report) ===
import os, subprocess, sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

REPO_URL = "https://github.com/developbyarya/DynamicVLA-Mujoco.git"
PINNED_COMMIT = "main"  # Pin to exact commit SHA after 00_setup passes
REPO_DIR = Path("/content/DynamicVLA-Mujoco")
DRIVE_ROOT = Path("/content/drive/MyDrive/mujoco_pol/planb")
DATASET_ARCHIVE = Path("/content/drive/MyDrive/mujoco_pol/prod/polarimetric_grasp_dataset.tar")
DRIVE_ASSETS_DIR = Path("/content/drive/MyDrive/mujoco_pol/prod/assets_transcg_mini")
LOCAL_DATA_DIR = Path("/content/data")

# 1. Mount Google Drive (Colab)
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    print("[setup] Not running in Colab; using local filesystem paths.")

# 2. Clone or update repo and check out pinned commit
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--all"], check=True)
subprocess.run(["git", "-C", str(REPO_DIR), "checkout", PINNED_COMMIT], check=True)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# 3. Record GPU / driver & install pinned dependencies if requirements.lock exists
subprocess.run(["nvidia-smi"], check=False)
req_lock = DRIVE_ROOT / "env" / "requirements.lock"
if req_lock.is_file():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_lock)], check=False)

# 4. Run polgrasp session setup (env record, EGL/osmesa check, local dataset extract)
from polgrasp.env_record import run_setup_session
SESSION = run_setup_session(
    drive_root=DRIVE_ROOT,
    repo_dir=REPO_DIR,
    dataset_archive=DATASET_ARCHIVE if DATASET_ARCHIVE.is_file() else None,
    local_data_dir=LOCAL_DATA_DIR,
    assets_src_dir=DRIVE_ASSETS_DIR if DRIVE_ASSETS_DIR.is_dir() else None,
)
print("Session ready:", SESSION)
"""


def _md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip().splitlines()],
    }


def _code_cell(code: str) -> dict[str, Any]:
    lines = code.rstrip().splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def _make_notebook(cells: list[dict[str, Any]], *, gpu: bool = True) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return {
        "cells": cells,
        "metadata": meta,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def generate_all(out_dir: Path = NOTEBOOKS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: dict[str, tuple[bool, list[dict[str, Any]]]] = {
        "00_setup.ipynb": (
            True,
            [
                _md_cell(
                    "# Plan B — `00_setup`: Runtime Verification, Dependencies & Smoke Tests\n\n"
                    "Checks GPU/driver, Python >= 3.12, PyTorch CUDA wheel compatibility, `MUJOCO_GL=egl` "
                    "(or `osmesa` fallback), `lerobot-train --help` flags, ACT backbone sharing, extracts "
                    "the dataset archive to `/content/data`, writes `env/<date>.json` + `env/requirements.lock`, "
                    "and runs T3 smoke tests (1 step/condition, 1 rollout, 1 checkpoint save & resume)."
                ),
                _code_cell(SHARED_SETUP_CELL),
                _code_cell(
                    """\
# Install LeRobot + MuJoCo if not already installed, respecting driver CUDA version
import subprocess, sys
from polgrasp.env_record import check_python_version, query_gpu_info, resolve_torch_wheel_advice

print("Python check:", check_python_version())
gpu = query_gpu_info()
advice = resolve_torch_wheel_advice(gpu.get("driver_version"))
print("GPU:", gpu)
print("PyTorch wheel advice:", advice)

if advice.get("needs_cu126"):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--index-url", "https://download.pytorch.org/whl/cu126", "torch", "torchvision"],
        check=True,
    )
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "mujoco", "trimesh", "pyyaml", "scipy", "matplotlib", "lerobot[dataset,training]"],
    check=True,
)
"""
                ),
                _code_cell(
                    """\
# Record verified environment + requirements.lock + cli_flags.md
from polgrasp.env_record import record_environment

env_file = record_environment(
    DRIVE_ROOT / "env",
    repo_dir=REPO_DIR,
    write_requirements_lock=True,
    run_gl_check=True,
    inspect_lerobot=True,
)
print("Saved environment record:", env_file)
print((DRIVE_ROOT / "env" / "cli_flags.md").read_text()[:2000])
"""
                ),
                _code_cell(
                    """\
# T1/T3: Verify dataset inventory & run T3 smoke tests (1 step per condition, 1 rollout, 1 save & resume)
from polgrasp.data import inspect_dataset_inventory
from polgrasp.pilot import run_t3_smoke_tests

inv = inspect_dataset_inventory(
    LOCAL_DATA_DIR / "lerobot_pol",
    LOCAL_DATA_DIR / "labels" / "episodes.jsonl",
    LOCAL_DATA_DIR / "labels" / "splits.json",
    report_path=DRIVE_ROOT / "reports" / "t1_inventory.md",
)
print("Dataset inventory:", inv)

smoke = run_t3_smoke_tests(
    drive_root=DRIVE_ROOT,
    local_data_dir=LOCAL_DATA_DIR,
    repo_root=REPO_DIR,
    train_config_path=REPO_DIR / "config" / "train.yaml",
    experiment_config_path=REPO_DIR / "config" / "experiment.yaml",
    report_path=DRIVE_ROOT / "reports" / "t3_smoke_tests.md",
)
print("Smoke tests all_passed:", smoke["all_passed"])
"""
                ),
            ],
        ),
        "01_pilot.ipynb": (
            True,
            [
                _md_cell(
                    "# Plan B — `01_pilot`: Speed/VRAM, Oracle Gate (S) & ACT Setting Choice\n\n"
                    "Runs Steps 1–4 of the pilot on the **validation split only** (never test poses), writes "
                    "`pilot/report.md`, and **stops for user approval** before freezing `config/train.yaml` "
                    "and launching `02_train`."
                ),
                _code_cell(SHARED_SETUP_CELL),
                _code_cell(
                    """\
# Step 1: Speed, VRAM, checkpoint size, and rollout benchmark
from polgrasp.eval import build_val_poses_from_labels
from polgrasp.pilot import measure_speed_and_vram

VAL_POSES_FILE = build_val_poses_from_labels(
    LOCAL_DATA_DIR / "labels" / "episodes.jsonl",
    LOCAL_DATA_DIR / "labels" / "splits.json",
    REPO_DIR / "config" / "experiment.yaml",
    DRIVE_ROOT / "pilot" / "val_poses.json",
)
SPEED_VRAM = measure_speed_and_vram(
    drive_root=DRIVE_ROOT,
    local_data_dir=LOCAL_DATA_DIR,
    repo_root=REPO_DIR,
    train_config_path=REPO_DIR / "config" / "train.yaml",
    experiment_config_path=REPO_DIR / "config" / "experiment.yaml",
    s_steps=500,
    c2_steps=200,
)
print("Projection (15 main runs):", SPEED_VRAM["projection_15_runs"])
"""
                ),
                _code_cell(
                    """\
# Steps 2-4: Oracle gate (act_S_s0) + C1/C2 setting variants on validation split ONLY
from pathlib import Path
from polgrasp.eval import evaluate_run
from polgrasp.manifest import create_planb_manifest
from polgrasp.pilot import summarize_val_jsonl, write_pilot_report
from polgrasp.train import run_single_training

PILOT_STEPS = 20000  # Adjust based on Step 1 speed projection
PILOT_VARIANTS = [
    {"run_id": "act_C1_s0_pilot_chunk40", "condition": "C1", "seed": 0, "overrides": {"chunk_size": 40, "n_action_steps": 20, "steps": PILOT_STEPS}},
    {"run_id": "act_C1_s0_pilot_chunk100", "condition": "C1", "seed": 0, "overrides": {"chunk_size": 100, "n_action_steps": 100, "steps": PILOT_STEPS}},
    {"run_id": "act_C2_s0_pilot_chunk40", "condition": "C2", "seed": 0, "overrides": {"chunk_size": 40, "n_action_steps": 20, "steps": PILOT_STEPS}},
]

pilot_mf_path = DRIVE_ROOT / "pilot" / "pilot_manifest.json"
if pilot_mf_path.is_file():
    from polgrasp.manifest import Manifest
    pilot_mf = Manifest.load(pilot_mf_path)
    pilot_mf.reset_interrupted_runs(save=True)
else:
    pilot_mf = create_planb_manifest(
        pilot_mf_path,
        seeds=(),
        include_gate=True,
        pilot_variants=PILOT_VARIANTS,
        frozen_config=str(REPO_DIR / "config" / "train.yaml"),
        split_file=str(LOCAL_DATA_DIR / "labels" / "splits.json"),
    )

# Train & evaluate gate + pilot runs on VALIDATION poses only
val_summaries = {}
for entry in pilot_mf.runs:
    if entry.status == "pending":
        run_single_training(
            pilot_mf,
            entry.run_id,
            drive_root=DRIVE_ROOT,
            local_data_dir=LOCAL_DATA_DIR,
            train_config_path=REPO_DIR / "config" / "train.yaml",
            env_record_path=Path(SESSION["env_record"]),
        )
    if entry.status == "trained":
        evaluate_run(
            pilot_mf,
            entry.run_id,
            eval_poses_file=VAL_POSES_FILE,
            results_dir=DRIVE_ROOT / "pilot" / "results",
            repo_root=REPO_DIR,
            update_manifest=True,
        )
    res_f = DRIVE_ROOT / "pilot" / "results" / f"{entry.run_id}.jsonl"
    if res_f.is_file():
        val_summaries[entry.run_id] = summarize_val_jsonl(res_f)

proposed = {
    "batch_size": 16,
    "steps": 100000,
    "chunk_size": 40,
    "n_action_steps": 20,
    "save_freq": SPEED_VRAM["projection_15_runs"]["recommended_save_freq_20min"],
}
report_md = write_pilot_report(
    drive_root=DRIVE_ROOT,
    speed_vram=SPEED_VRAM,
    oracle_val=val_summaries.get("act_S_s0", {"n": 0, "overall_success": 0.0, "by_material": {"matte": 0.0, "metal": 0.0, "glass": 0.0}}),
    pilot_variants_val={k: v for k, v in val_summaries.items() if k != "act_S_s0"},
    proposed_frozen_act=proposed,
)
print("STOP GATE (T4): Review pilot report before running 02_train ->", report_md)
print(report_md.read_text())
"""
                ),
            ],
        ),
        "02_train.ipynb": (
            True,
            [
                _md_cell(
                    "# Plan B — `02_train`: Resumable Main Grid Training (Seed-Major Order)\n\n"
                    "Reads `manifest.json` on Drive, resets any interrupted `training` entry, and trains "
                    "pending runs one by one via `lerobot-train` subprocess. Safe to re-run after any disconnect."
                ),
                _code_cell(SHARED_SETUP_CELL),
                _code_cell(
                    """\
# Run pending training entries in seed-major order (set SEEDS=(0,) for T6, then (1, 2) for T8)
from pathlib import Path
from polgrasp.train import run_pending

MANIFEST_PATH = DRIVE_ROOT / "manifest.json"
FROZEN_TRAIN_CFG = DRIVE_ROOT / "config" / "train.yaml"
if not FROZEN_TRAIN_CFG.is_file():
    FROZEN_TRAIN_CFG = REPO_DIR / "config" / "train.yaml"

SEEDS = (0,)               # Change to (1, 2) after T7 review
MAX_HOURS = 10.0           # Session budget guard
EST_HOURS_PER_RUN = 4.0    # Replace with Step 1 measured hours/run

finished = run_pending(
    MANIFEST_PATH,
    drive_root=DRIVE_ROOT,
    local_data_dir=LOCAL_DATA_DIR,
    train_config_path=FROZEN_TRAIN_CFG,
    env_record_path=Path(SESSION["env_record"]),
    max_hours=MAX_HOURS,
    estimated_hours_per_run=EST_HOURS_PER_RUN,
    phases=("main",),
    seeds=SEEDS,
)
print("Completed training runs this session:", finished)
"""
                ),
            ],
        ),
        "03_eval.ipynb": (
            True,
            [
                _md_cell(
                    "# Plan B — `03_eval`: Resumable Closed-Loop MuJoCo Evaluation (300 Rollouts / Run)\n\n"
                    "Runs in a separate notebook/session from training (can use a cheaper L4 or T4 GPU). "
                    "Appends & fsyncs 1 JSONL line per rollout to Drive (`results/<run_id>.jsonl`), so a "
                    "disconnect loses at most one rollout."
                ),
                _code_cell(SHARED_SETUP_CELL),
                _code_cell(
                    """\
# Evaluate all `trained` runs on the fixed held-out test poses (50 poses/mesh x 3 materials = 300 rollouts)
from polgrasp.eval import evaluate_pending

MANIFEST_PATH = DRIVE_ROOT / "manifest.json"
EVAL_POSES_FILE = LOCAL_DATA_DIR / "labels" / "eval_poses.json"
if not EVAL_POSES_FILE.is_file():
    EVAL_POSES_FILE = DRIVE_ROOT / "eval_poses.json"

SEEDS = (0,)  # Change to (1, 2) for T8

summaries = evaluate_pending(
    MANIFEST_PATH,
    eval_poses_file=EVAL_POSES_FILE,
    results_dir=DRIVE_ROOT / "results",
    repo_root=REPO_DIR,
    phases=("main",),
    seeds=SEEDS,
    export_videos_dir=DRIVE_ROOT / "videos",
    max_videos_per_run=6,
)
print("Evaluated runs:", summaries)
"""
                ),
            ],
        ),
        "04_report.ipynb": (
            False,
            [
                _md_cell(
                    "# Plan B — `04_report`: Bootstrap Intervals, Paired Comparisons, Failure Modes & Plots\n\n"
                    "CPU-only notebook (no GPU needed). Aggregates `results/*.jsonl` into `report/planb_final_report.md` "
                    "and saves summary charts."
                ),
                _code_cell(SHARED_SETUP_CELL),
                _code_cell(
                    """\
# Aggregate all completed main-grid results into final tables, paired bootstrap CIs, and plots
from polgrasp.report import generate_planb_report

DEVIATIONS = [
    # Record any deviation from Plan B here (e.g., mixed GPUs, reduced steps, fewer seeds).
]

res = generate_planb_report(
    results_dir=DRIVE_ROOT / "results",
    report_dir=DRIVE_ROOT / "report",
    manifest_path=DRIVE_ROOT / "manifest.json",
    n_resamples=5000,
    deviations=DEVIATIONS,
)
print("Report generated:", res)
print((DRIVE_ROOT / "report" / "planb_final_report.md").read_text())
"""
                ),
            ],
        ),
        "05_upload_hf.ipynb": (
            False,
            [
                _md_cell(
                    "# Plan B Utility — `05_upload_hf`: Upload Dataset `prod` dari Google Drive ke Hugging Face Hub\n\n"
                    "- **CPU-only (0 Colab GPU compute units!)** — pilih Runtime → Change runtime type → CPU.\n"
                    "- Membaca langsung dari Google Drive ter-mount (`/content/drive/MyDrive/mujoco_pol/prod`).\n"
                    "- Memakai `HfApi.upload_large_folder` (*resumable* jika sesi putus + akselerasi `hf-xet`).\n"
                    "- Otomatis memastikan kartu dataset berlisensi `cc-by-nc-sa-4.0` (TransCG) dan membuat tag "
                    "`codebase_version` (`v3.0`) agar bisa langsung dimuat lewat `LeRobotDataset(repo_id)`."
                ),
                _code_cell(
                    """\
# 1. Mount Google Drive, clone/pull repo, dan pasang huggingface_hub + hf-xet (CPU-only)
import subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/developbyarya/DynamicVLA-Mujoco.git"
REPO_DIR = Path("/content/DynamicVLA-Mujoco")
DRIVE_PROD_DIR = Path("/content/drive/MyDrive/mujoco_pol/prod")

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    print("[hf_sync] Not running in Colab; using local paths.")

if not REPO_DIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf-xet"], check=True)
"""
                ),
                _code_cell(
                    """\
# 2. Pre-flight check isi folder prod di Google Drive
import json
from polgrasp.hf_sync import inspect_drive_prod_folder

preflight = inspect_drive_prod_folder(DRIVE_PROD_DIR)
print(json.dumps(preflight, indent=2))
"""
                ),
                _code_cell(
                    """\
# 3. Login Hugging Face (otomatis cek Colab Secret 'HF_TOKEN', atau tampilkan form login interaktif)
from huggingface_hub import notebook_login
from polgrasp.hf_sync import resolve_colab_hf_token

if resolve_colab_hf_token():
    print("HF_TOKEN terdeteksi dari Colab Secrets / environment.")
else:
    notebook_login()
"""
                ),
                _code_cell(
                    """\
# 4. Jalankan upload resumable ke Hugging Face Hub (+ opsional buat arsip .tar Plan B T1 di Drive)
import json
from polgrasp.hf_sync import sync_drive_prod_to_hf

HF_REPO = "developbyarya/polarimetric-grasp-mujoco"
HF_PRIVATE = True                               # True = private, False = public
UPLOAD_SIDECAR = False                          # Set True jika ingin ikut unggah ~55 GB pol_sidecar/ (ke repo '-sidecar')
HF_SIDECAR_REPO = None                          # Default otomatis: f"{HF_REPO}-sidecar" jika UPLOAD_SIDECAR=True
STAGE_LEROBOT_LOCALLY = True                    # Salin lerobot_pol (~14 GB) ke SSD lokal /content agar hashing & upload jauh lebih cepat
PACK_PLANB_ARCHIVE = False                      # Sudah dibuat (12,49 GB); set True jika ingin buat ulang arsip .tar di Drive

receipt = sync_drive_prod_to_hf(
    drive_prod_dir=DRIVE_PROD_DIR,
    hf_repo=HF_REPO,
    hf_sidecar_repo=HF_SIDECAR_REPO,
    private=HF_PRIVATE,
    upload_sidecar=UPLOAD_SIDECAR,
    include_labels=True,
    include_reports=True,
    stage_lerobot_locally=STAGE_LEROBOT_LOCALLY,
    pack_planb_archive=PACK_PLANB_ARCHIVE,
    dry_run=False,
)
print(json.dumps(receipt, indent=2))
"""
                ),
            ],
        ),
    }

    written: list[Path] = []
    for fname, (needs_gpu, cells) in specs.items():
        nb = _make_notebook(cells, gpu=needs_gpu)
        out_path = out_dir / fname
        out_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
        written.append(out_path)
    return written


if __name__ == "__main__":
    paths = generate_all()
    print(f"Generated {len(paths)} Plan B notebooks: {[p.name for p in paths]}")
