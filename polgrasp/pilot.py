"""Pilot workflow (`01_pilot`) and T3 smoke tests for Plan B.

Implements the four pilot steps cleanly on the VALIDATION split only (never test poses):
  Step 1. Speed & VRAM benchmark (`act_S_s0` 500 steps, `C2` 200 steps, rollout speed).
  Step 2. Oracle gate (`act_S_s0` validation success >= 80% Go / < 80% No-Go).
  Step 3. Setting sweep on C1 & C2 (chunk_size/n_action_steps, steps, batch_size).
  Step 4. Perception gate (C1 >= 30%, C2 >= C1 - margin).
Writes `pilot/report.md` and STOPS for user decision before `02_train` begins.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from polgrasp.data import materialize_condition_dataset, split_episode_ids
from polgrasp.env_record import query_gpu_info
from polgrasp.eval import build_val_poses_from_labels, evaluate_run, run_smoke_rollout
from polgrasp.manifest import MAIN_CONDITIONS, Manifest, create_planb_manifest
from polgrasp.train import (
    _find_latest_checkpoint,
    _run_subprocess_tee,
    build_lerobot_train_cmd,
    run_single_training,
)

L4_UNITS_PER_HOUR = (1.7, 1.9)
T4_UNITS_PER_HOUR = 1.2


def run_t3_smoke_tests(
    *,
    drive_root: Path,
    local_data_dir: Path,
    repo_root: Path,
    train_config_path: Path,
    experiment_config_path: Path,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """T3 Smoke Tests: 1 training step per condition (S, C1..C5), 1 rollout, 1 save + resume."""
    train_cfg = yaml.safe_load(Path(train_config_path).read_text(encoding="utf-8")) or {}
    lerobot_dir = Path(local_data_dir) / "lerobot_pol"
    labels_file = Path(local_data_dir) / "labels" / "episodes.jsonl"
    splits_file = Path(local_data_dir) / "labels" / "splits.json"
    train_eps = split_episode_ids(labels_file, splits_file, "train")

    smoke_root = Path(drive_root) / "smoke_t3"
    smoke_root.mkdir(parents=True, exist_ok=True)
    views_dir = Path("/content/work_views_smoke") if Path("/content").exists() else smoke_root / "views"

    cond_results: dict[str, Any] = {}
    for cond in ("S", "C1", "C2", "C3", "C4", "C5"):
        vdir = materialize_condition_dataset(lerobot_dir, labels_file, views_dir / f"view_{cond}", cond)
        out_dir = smoke_root / f"step1_{cond}"
        if out_dir.exists():
            import shutil

            shutil.rmtree(out_dir, ignore_errors=True)
        cmd = build_lerobot_train_cmd(
            dataset_root=vdir,
            output_dir=out_dir,
            train_cfg=train_cfg,
            seed=0,
            train_episode_ids=train_eps,
            overrides={"steps": 1, "save_freq": 1, "batch_size": 2},
        )
        t0 = time.perf_counter()
        rc = _run_subprocess_tee(cmd, smoke_root / f"step1_{cond}.log")
        cond_results[cond] = {
            "returncode": rc,
            "ok": rc == 0,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    # Checkpoint save + resume smoke test on C1 (step 1 -> resume to step 2)
    c1_out = smoke_root / "step1_C1"
    ckpt = _find_latest_checkpoint(c1_out)
    resume_res: dict[str, Any] = {"ok": False, "ckpt": str(ckpt) if ckpt else None}
    if ckpt is not None:
        # Bump target steps in train_config.json from 1 -> 2 and verify resume
        cfg_json = ckpt / "pretrained_model" / "train_config.json"
        if not cfg_json.is_file():
            cfg_json = ckpt / "train_config.json"
        if cfg_json.is_file():
            cfg_data = json.loads(cfg_json.read_text(encoding="utf-8"))
            cfg_data["steps"] = 2
            cfg_json.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
        cmd_res = build_lerobot_train_cmd(
            dataset_root=views_dir / "view_C1",
            output_dir=c1_out,
            train_cfg=train_cfg,
            seed=0,
            resume_checkpoint=ckpt,
        )
        rc_r = _run_subprocess_tee(cmd_res, smoke_root / "step1_C1_resume.log")
        resume_res = {"ok": rc_r == 0, "returncode": rc_r, "ckpt": str(ckpt)}

    rollout_res = run_smoke_rollout(experiment_config_path, repo_root=repo_root, max_steps=20)
    summary = {
        "conditions": cond_results,
        "resume": resume_res,
        "rollout": rollout_res,
        "all_passed": all(v["ok"] for v in cond_results.values()) and bool(resume_res["ok"]) and bool(rollout_res["ok"]),
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            "# Plan B T3 — Smoke Tests Report\n\n"
            f"- All passed: **{summary['all_passed']}**\n\n"
            f"```json\n{json.dumps(summary, indent=2)}\n```\n",
            encoding="utf-8",
        )
    return summary


def measure_speed_and_vram(
    *,
    drive_root: Path,
    local_data_dir: Path,
    repo_root: Path,
    train_config_path: Path,
    experiment_config_path: Path,
    s_steps: int = 500,
    c2_steps: int = 200,
) -> dict[str, Any]:
    """Pilot Step 1: measure steps/s, peak VRAM, checkpoint size, and rollout speed."""
    train_cfg = yaml.safe_load(Path(train_config_path).read_text(encoding="utf-8")) or {}
    lerobot_dir = Path(local_data_dir) / "lerobot_pol"
    labels_file = Path(local_data_dir) / "labels" / "episodes.jsonl"
    splits_file = Path(local_data_dir) / "labels" / "splits.json"
    train_eps = split_episode_ids(labels_file, splits_file, "train")

    bench_dir = Path(drive_root) / "pilot" / "bench_step1"
    bench_dir.mkdir(parents=True, exist_ok=True)
    views_dir = Path("/content/work_views") if Path("/content").exists() else bench_dir / "views"

    measurements: dict[str, Any] = {"gpu": query_gpu_info(), "runs": {}}
    for cond, n_steps in (("S", s_steps), ("C2", c2_steps)):
        vdir = materialize_condition_dataset(lerobot_dir, labels_file, views_dir / f"view_{cond}", cond)
        out_dir = bench_dir / f"bench_{cond}"
        cmd = build_lerobot_train_cmd(
            dataset_root=vdir,
            output_dir=out_dir,
            train_cfg=train_cfg,
            seed=0,
            train_episode_ids=train_eps,
            overrides={"steps": n_steps, "save_freq": n_steps},
        )
        t0 = time.perf_counter()
        if out_dir.exists():
            import shutil

            shutil.rmtree(out_dir, ignore_errors=True)
        bench_log = bench_dir / f"bench_{cond}.log"
        rc = _run_subprocess_tee(cmd, bench_log)
        dt = max(time.perf_counter() - t0, 1e-6)

        ckpt = _find_latest_checkpoint(out_dir)
        ckpt_mb = 0.0
        if ckpt is not None and ckpt.exists():
            ckpt_mb = sum(p.stat().st_size for p in ckpt.rglob("*") if p.is_file()) / (1024**2)

        # Parse peak VRAM if logged by LeRobot/PyTorch
        log_txt = bench_log.read_text(encoding="utf-8", errors="ignore")
        vram_matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:GB|GiB)", log_txt)
        measurements["runs"][cond] = {
            "returncode": rc,
            "steps": n_steps,
            "elapsed_seconds": round(dt, 2),
            "steps_per_second": round(n_steps / dt, 3),
            "checkpoint_mb": round(ckpt_mb, 1),
            "vram_mentions_gb": [float(x) for x in vram_matches[-5:]],
        }

    rollout = run_smoke_rollout(experiment_config_path, repo_root=repo_root, max_steps=90)
    measurements["rollout_benchmark"] = rollout

    # Project 15 main runs at configured steps
    target_steps = int(((train_cfg.get("policies") or {}).get("act") or {}).get("steps", 100000))
    c2_sps = max(float(measurements["runs"]["C2"]["steps_per_second"]), 1e-6)
    hours_per_run = (target_steps / c2_sps) / 3600.0
    total_train_hours = hours_per_run * 15.0
    eval_sec_per_rollout = float(rollout["elapsed_seconds"])
    eval_hours_per_run = (300.0 * eval_sec_per_rollout) / 3600.0

    measurements["projection_15_runs"] = {
        "assumed_steps": target_steps,
        "train_hours_per_run": round(hours_per_run, 2),
        "total_train_hours_15_runs": round(total_train_hours, 2),
        "l4_units_train_range": [
            round(total_train_hours * L4_UNITS_PER_HOUR[0], 1),
            round(total_train_hours * L4_UNITS_PER_HOUR[1], 1),
        ],
        "eval_hours_per_run_300_rollouts": round(eval_hours_per_run, 2),
        "t4_eval_units_15_runs": round(eval_hours_per_run * 15.0 * T4_UNITS_PER_HOUR, 1),
        "recommended_save_freq_20min": max(500, int(round((c2_sps * 1200.0) / 500.0) * 500)),
    }

    (bench_dir / "speed_vram.json").write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")
    return measurements


def summarize_val_jsonl(result_jsonl: Path) -> dict[str, Any]:
    recs = [json.loads(ln) for ln in Path(result_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    overall = float(np.mean([r["success"] for r in recs])) if recs else 0.0
    by_mat = {}
    for mat in ("matte", "metal", "glass"):
        sub = [r for r in recs if r["material"] == mat]
        by_mat[mat] = float(np.mean([r["success"] for r in sub])) if sub else 0.0
    return {"n": len(recs), "overall_success": overall, "by_material": by_mat}


def write_pilot_report(
    *,
    drive_root: Path,
    speed_vram: dict[str, Any],
    oracle_val: dict[str, Any],
    pilot_variants_val: dict[str, dict[str, Any]],
    proposed_frozen_act: dict[str, Any],
    oracle_threshold: float = 0.80,
    c1_threshold: float = 0.30,
) -> Path:
    """Write `pilot/report.md` and clearly state Go/No-Go gate calls before stopping for user review."""
    oracle_rate = float(oracle_val.get("overall_success", 0.0))
    oracle_go = oracle_rate >= oracle_threshold

    c1_rates = [v["overall_success"] for k, v in pilot_variants_val.items() if "_C1_" in k]
    c2_rates = [v["overall_success"] for k, v in pilot_variants_val.items() if "_C2_" in k]
    best_c1 = max(c1_rates) if c1_rates else 0.0
    best_c2 = max(c2_rates) if c2_rates else 0.0
    perception_go = (best_c1 >= c1_threshold) and (best_c2 >= best_c1 - 0.05)

    proj = speed_vram.get("projection_15_runs") or {}
    lines = [
        "# Plan B — Pilot Report (`01_pilot`)",
        "",
        "> **STOP GATE (T4)**: Review the measured speeds, gate results, and proposed frozen settings below before approving `02_train`.",
        "",
        "## 1. Speed, VRAM, and Compute Budget Projection",
        "",
        f"- GPU measured: `{speed_vram.get('gpu', {}).get('gpu_name')}`",
        f"- Oracle `S` speed: `{speed_vram.get('runs', {}).get('S', {}).get('steps_per_second')} steps/s`",
        f"- Image `C2` speed: `{speed_vram.get('runs', {}).get('C2', {}).get('steps_per_second')} steps/s`",
        f"- Checkpoint size (`C2`): `{speed_vram.get('runs', {}).get('C2', {}).get('checkpoint_mb')} MB`",
        f"- Recommended `save_freq` (~20 min max loss): `{proj.get('recommended_save_freq_20min')}` steps",
        f"- Projected 15 main runs ({proj.get('assumed_steps')} steps): **{proj.get('total_train_hours_15_runs')} h** "
        f"(L4 units: `{proj.get('l4_units_train_range')}`)",
        f"- Projected evaluation (15 × 300 rollouts): **{proj.get('eval_hours_per_run_300_rollouts')} h/run** "
        f"(T4 units: `{proj.get('t4_eval_units_15_runs')}`)",
        "",
        "## 2. Go / No-Go Gates (Validation Split Only — Never Test Poses)",
        "",
        f"- **Oracle Gate (`act_S_s0`)**: `{oracle_rate * 100:.1f}%` (threshold >= `{oracle_threshold * 100:.0f}%`) -> **{'GO' if oracle_go else 'NO-GO'}**",
        f"- **Perception Gate (`C1` / `C2`)**: best `C1 = {best_c1 * 100:.1f}%`, best `C2 = {best_c2 * 100:.1f}%` -> **{'GO' if perception_go else 'NO-GO'}**",
        "",
        "## 3. Pilot Variants Validation Table",
        "",
        "| Run ID | Overall | Matte | Metal | Glass | N |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| `act_S_s0` | {oracle_rate*100:.1f}% | {oracle_val['by_material']['matte']*100:.1f}% | "
        f"{oracle_val['by_material']['metal']*100:.1f}% | {oracle_val['by_material']['glass']*100:.1f}% | {oracle_val['n']} |",
    ]
    for rid, res in sorted(pilot_variants_val.items()):
        bm = res["by_material"]
        lines.append(
            f"| `{rid}` | {res['overall_success']*100:.1f}% | {bm['matte']*100:.1f}% | "
            f"{bm['metal']*100:.1f}% | {bm['glass']*100:.1f}% | {res['n']} |"
        )

    lines += [
        "",
        "## 4. Proposed Frozen ACT Settings (`config/train.yaml`)",
        "",
        "```yaml",
        yaml.safe_dump(proposed_frozen_act, sort_keys=False).strip(),
        "```",
        "",
        "## Next Action",
        "",
        "Waiting for user approval before running **T5 (Freeze settings & manifest)** and **T6 (`02_train` + `03_eval` Seed 0)**.",
    ]

    report_path = Path(drive_root) / "pilot" / "report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def freeze_config_and_manifest(
    *,
    train_config_path: Path,
    drive_manifest_path: Path,
    frozen_act_settings: dict[str, Any],
    split_file: str = "data/labels/splits.json",
) -> Manifest:
    """T5: Freeze ACT settings into `config/train.yaml` and create the full 15-run + gate `manifest.json`."""
    train_config_path = Path(train_config_path)
    cfg = yaml.safe_load(train_config_path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("policies", {}).setdefault("act", {}).update(frozen_act_settings)
    train_config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    manifest = create_planb_manifest(
        drive_manifest_path,
        seeds=(0, 1, 2),
        include_gate=True,
        frozen_config=str(train_config_path),
        split_file=split_file,
        save=True,
    )
    return manifest
