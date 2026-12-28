"""Plan E T4/T5/T6: Closed-loop MuJoCo rollout, Plan D intervention hooks, and statistics for PolAdapter SmolVLA.

Reuses the exact `PolSimEnv`, `eval_poses.json` (300 rollouts/run), rollout seeds, success rule
(>= 10 cm lift held for 1 s), automatic failure labeling, and per-rollout atomic JSONL schema as Plans B/C/D.

Supplies:
  - Camera slots: `camera1` = wrist_rgb, `camera2` = polar_rgb, `camera3` = global_rgb (ALL RGB, identical to V1).
  - Side-channel key `observation.pol`:
      A2 : polar_rgb
      A3 : polar_pol [DoLP, 0.5*sin2theta+0.5, 0.5*cos2theta+0.5]
      A4 : donor polar_pol from fixed pose-seed derangement (`mapping_seed=20261222`)
      A5 : concat([polar_rgb, polar_pol], axis=2) (6 channels, optional)
      A6 : polar_pol (same input as A3; adapter stem frozen in Stage B)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from polgrasp.adapter.label_bank import build_pose_seed_shuffle_map
from polgrasp.adapter.model import ADAPTER_BATCH_KEY, SmolVLAPolAdapterPolicy
from polgrasp.analysis.interventions import apply_intervention
from polgrasp.eval import (
    MATERIALS,
    append_rollout_record,
    load_completed_rollout_keys,
)
from polgrasp.video import compose_rollout_frame, select_video_sample_keys, write_mp4_frames
from polgrasp.vla_data import VLA_INSTRUCTION_DEFAULT

MAT_SEED_OFFSET = {"matte": 1, "metal": 2, "glass": 3}
PLAN_E_SHUFFLE_SEED = 20261222


def build_adapter_vla_obs_from_pol_env(
    obs: dict[str, Any],
    condition: str,
    *,
    instruction: str = VLA_INSTRUCTION_DEFAULT,
    donor_polar_pol: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert `PolSimEnv.get_pol_observation()` dict into Plan E camera1/2/3 (all RGB) + `observation.pol`."""
    cond = str(condition).strip()
    cams = obs["cameras"]
    wrist_rgb = cams["wrist"]["rgb"]
    polar_rgb = cams["polar"]["rgb"]
    global_rgb = cams["global"]["rgb"]

    if cond == "A2":
        pol_slot = polar_rgb
    elif cond in ("A3", "A6"):
        pol_slot = cams["polar"]["pol_img"]
    elif cond == "A4":
        if donor_polar_pol is None:
            raise ValueError("A4 evaluation requires `donor_polar_pol` from a different pose seed.")
        pol_slot = donor_polar_pol
    elif cond == "A5":
        pol_slot = np.concatenate([polar_rgb, cams["polar"]["pol_img"]], axis=2)
    else:
        raise ValueError(f"Unknown Plan E adapter condition: {condition!r}")

    return {
        "observation.state": np.asarray(obs["observation.state"], dtype=np.float32),
        "observation.images.camera1": wrist_rgb,
        "observation.images.camera2": polar_rgb,
        "observation.images.camera3": global_rgb,
        ADAPTER_BATCH_KEY: pol_slot,
        "task": str(instruction),
    }


def _to_adapter_batch(vla_obs: dict[str, Any], device: Any) -> dict[str, Any]:
    """Convert HWC uint8/float images (including 3-ch or 6-ch `observation.pol`) + state + task into batched tensors."""
    import torch

    batch: dict[str, Any] = {}
    for k, v in vla_obs.items():
        if k == "task":
            batch[k] = str(v)
        elif k.startswith("observation.images.") or k == ADAPTER_BATCH_KEY:
            arr = np.asarray(v)
            if arr.ndim == 3 and arr.shape[2] in (3, 6):
                arr = np.transpose(arr, (2, 0, 1))
            t = torch.from_numpy(np.ascontiguousarray(arr)).float()
            if t.numel() > 0 and float(t.max()) > 1.5:
                t = t / 255.0
            batch[k] = t.unsqueeze(0).to(device)
        else:
            t = torch.from_numpy(np.asarray(v, dtype=np.float32))
            if t.ndim == 1:
                t = t.unsqueeze(0)
            batch[k] = t.to(device)
    return batch


def load_adapter_bundle(checkpoint_dir: str | Path, device: str = "cuda") -> tuple[SmolVLAPolAdapterPolicy, Any, Any, Any]:
    """Load `SmolVLAPolAdapterPolicy` + saved LeRobot preprocessor & postprocessor."""
    import torch

    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    policy, preprocessor, postprocessor = SmolVLAPolAdapterPolicy.from_pretrained(checkpoint_dir, device=dev)
    return policy, preprocessor, postprocessor, dev


def run_single_adapter_rollout(
    env: Any,
    bundle: tuple[SmolVLAPolAdapterPolicy, Any, Any, Any],
    *,
    pose_entry: dict[str, Any],
    material: str,
    condition: str,
    max_steps: int,
    rollout_seed: int,
    mesh_name: str,
    run_id: str,
    instruction: str = VLA_INSTRUCTION_DEFAULT,
    donor_polar_pol: np.ndarray | None = None,
    intervention: str = "I0_none",
    intervention_target_key: str | None = None,
    intervention_donor_img: np.ndarray | None = None,
    pol_noise_mult: float = 1.0,
    record_frames: list[np.ndarray] | None = None,
    min_lift_m: float = 0.10,
    hold_duration_s: float = 1.0,
) -> dict[str, Any]:
    """Execute one closed-loop rollout of `SmolVLAPolAdapterPolicy` in `PolSimEnv`."""
    import torch
    from polgrasp.analysis.m3_dose_response import make_scaled_dofp_params

    policy, preprocessor, postprocessor, device = bundle
    torch.manual_seed(int(rollout_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(rollout_seed))
    policy.reset()

    pose_seed = int(pose_entry["pose_seed"])
    p_arr = np.asarray(pose_entry["object_pose"], dtype=np.float64)
    env.reset_seed(pose_seed, material=material, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
    init_z = float(env.get_object_pose()[0][2])

    # Optional M3a test-time polarization sensor noise scaling (never mutates env permanently)
    orig_dofp_params = dict(env.dofp_params) if hasattr(env, "dofp_params") else None
    if float(pol_noise_mult) != 1.0 and orig_dofp_params is not None:
        env.dofp_params = make_scaled_dofp_params(orig_dofp_params, float(pol_noise_mult))

    hold_steps_req = max(1, int(round(hold_duration_s * env.pol_fps)))
    consec_hold = 0
    time_to_success: int | None = None
    grasp_attempt = False
    ever_lifted = False
    had_collision = False
    max_lift_m = 0.0
    include_polar = (condition in ("A3", "A5", "A6")) or (record_frames is not None)
    infer_secs = 0.0
    n_steps_run = 0

    try:
        for step_i in range(int(max_steps)):
            obs = env.get_pol_observation(
                sensor_seed=rollout_seed * 10000 + step_i,
                include_polar=include_polar,
                step_idx=step_i,
            )
            vla_obs = build_adapter_vla_obs_from_pol_env(
                obs,
                condition,
                instruction=instruction,
                donor_polar_pol=donor_polar_pol,
            )
            if intervention != "I0_none":
                tgt_k = intervention_target_key or ADAPTER_BATCH_KEY
                vla_obs = apply_intervention(
                    vla_obs,
                    intervention=intervention,
                    policy_family="smolvla",
                    target_key=tgt_k,
                    donor_img=intervention_donor_img,
                )

            t_inf0 = time.perf_counter()
            batch = _to_adapter_batch(vla_obs, device)
            batch = preprocessor(batch)
            with torch.inference_mode(), torch.amp.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
            ):
                action_t = policy.select_action(batch)
            action_t = postprocessor(action_t)
            action = action_t.squeeze(0).detach().float().cpu().numpy().astype(np.float32).reshape(-1)[:8]
            infer_secs += time.perf_counter() - t_inf0
            n_steps_run += 1

            env.step_control(action)
            obj_z = float(env.get_object_pose()[0][2])
            lift_m = obj_z - init_z
            max_lift_m = max(max_lift_m, lift_m)

            if record_frames is not None:
                cams = obs["cameras"]
                hdr = f"{run_id} ({condition}/{intervention}) | {mesh_name} ({material}) seed={pose_seed} | step={step_i:03d} | lift={lift_m*100:+.1f}cm"
                pol_vis = vla_obs[ADAPTER_BATCH_KEY]
                if pol_vis.shape[2] == 6:
                    pol_vis = pol_vis[:, :, 3:]
                record_frames.append(
                    compose_rollout_frame(
                        global_rgb=cams["global"]["rgb"],
                        polar_rgb=cams["polar"]["rgb"],
                        wrist_rgb=cams["wrist"]["rgb"],
                        polar_pol=pol_vis,
                        header_text=hdr,
                        panel_h=env.pol_height,
                        panel_w=env.pol_width,
                    )
                )

            contacts = env.get_object_contacts()
            if contacts["both_fingers"] and float(action[7]) > 0.5:
                grasp_attempt = True
            if lift_m >= 0.04 and contacts["both_fingers"]:
                ever_lifted = True
            if env.check_arm_table_collision():
                had_collision = True

            if lift_m >= min_lift_m and contacts["both_fingers"]:
                consec_hold += 1
                if consec_hold >= hold_steps_req and time_to_success is None:
                    time_to_success = step_i - hold_steps_req + 1
                    break
            else:
                consec_hold = 0
    finally:
        if orig_dofp_params is not None:
            env.dofp_params = orig_dofp_params

    success = time_to_success is not None
    if success:
        failure_type = "success"
    elif had_collision:
        failure_type = "collision"
    elif ever_lifted or grasp_attempt:
        failure_type = "slip"
    elif max_lift_m < 0.01:
        failure_type = "miss"
    else:
        failure_type = "timeout"

    return {
        "pose_seed": pose_seed,
        "material": material,
        "condition": condition,
        "success": bool(success),
        "grasp_attempt": bool(grasp_attempt),
        "time_to_success_steps": time_to_success,
        "failure_type": failure_type,
        "max_lift_m": float(max_lift_m),
        "steps_executed": int(n_steps_run),
        "inference_ms_per_step": round(1000.0 * infer_secs / max(n_steps_run, 1), 2),
    }


def evaluate_adapter_run(
    *,
    run_id: str,
    condition: str,
    checkpoint_dir: str | Path,
    eval_poses_file: Path,
    result_jsonl: Path,
    repo_root: Path,
    analysis_id: str | None = None,
    intervention: str = "I0_none",
    intervention_target_key: str | None = None,
    pol_noise_mult: float = 1.0,
    level: str | float | None = None,
    rollout_seed_offset: int = 0,
    instruction: str = VLA_INSTRUCTION_DEFAULT,
    time_limit_factor: float = 1.5,
    materials: tuple[str, ...] = MATERIALS,
    max_poses_per_mesh: int | None = None,
    shuffle_mapping_seed: int = PLAN_E_SHUFFLE_SEED,
    export_videos_dir: Path | None = None,
    max_videos: int = 6,
    shard_index: int = 0,
    num_shards: int = 1,
    existing_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Resumable closed-loop evaluation (300 or 150 rollouts) for Plan E adapter conditions and T6 interventions."""
    from pol_env import PolSimEnv

    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    median_steps = int(eval_data.get("median_expert_steps", 90))
    max_steps = max(40, int(round(median_steps * float(time_limit_factor))))

    result_jsonl = Path(result_jsonl)
    result_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed_keys = load_completed_rollout_keys(result_jsonl)
    if existing_jsonl is not None and Path(existing_jsonl).is_file():
        completed_keys |= load_completed_rollout_keys(Path(existing_jsonl))

    trimmed_meshes: dict[str, Any] = {}
    for m_name, m_info in eval_data["meshes"].items():
        poses = list(m_info["poses"])
        if max_poses_per_mesh is not None:
            poses = poses[: int(max_poses_per_mesh)]
        trimmed_meshes[m_name] = {**m_info, "poses": poses}
    eval_view = {**eval_data, "meshes": trimmed_meshes}
    total_expected = sum(len(m["poses"]) for m in trimmed_meshes.values()) * len(materials)

    bundle = load_adapter_bundle(checkpoint_dir)
    video_keys = (
        select_video_sample_keys(eval_view, materials=materials, max_videos=int(max_videos))
        if export_videos_dir is not None and int(max_videos) > 0
        else set()
    )
    exported_videos: list[str] = []

    t0 = time.perf_counter()
    new_rollouts = 0
    need_a4_donor = (condition == "A4")
    need_iv_donor = intervention in ("I1_shuffle", "context_shuffle")

    for m_name, m_info in trimmed_meshes.items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=float(m_info.get("scale", 1.0)))
        try:
            # Always derive fixed pose-seed derangement over FULL 50 poses of eval_poses.json so mapping is identical
            full_poses = list(eval_data["meshes"][m_name]["poses"])
            full_seeds = [int(p["pose_seed"]) for p in full_poses]
            pose_shuffle_map = build_pose_seed_shuffle_map(full_seeds, seed=int(shuffle_mapping_seed))
            seed_to_pose_entry = {int(p["pose_seed"]): p for p in full_poses}

            poses_list = list(m_info["poses"])
            # Pre-render donor frames lazily only for seeds actually referenced
            donor_cache: dict[tuple[int, str, str], np.ndarray] = {}

            def _get_donor_frame(src_pose_seed: int, mat: str, stream_key: str) -> np.ndarray:
                d_seed = pose_shuffle_map[int(src_pose_seed)]
                assert d_seed != int(src_pose_seed), f"Shuffle map leaked identical seed {src_pose_seed}"
                ck = (d_seed, mat, stream_key)
                if ck not in donor_cache:
                    pe = seed_to_pose_entry[d_seed]
                    pa = np.asarray(pe["object_pose"], dtype=np.float64)
                    env.reset_seed(d_seed, material=mat, object_pose=(pa[:3], pa[3:7]), settle=False)
                    need_p = stream_key in (ADAPTER_BATCH_KEY, "polar_pol")
                    obs_d = env.get_pol_observation(
                        sensor_seed=d_seed * 10000 + MAT_SEED_OFFSET[mat],
                        include_polar=need_p,
                        step_idx=0,
                    )
                    if stream_key == "observation.images.camera1":
                        donor_cache[ck] = obs_d["cameras"]["wrist"]["rgb"].copy()
                    elif stream_key == "observation.images.camera2":
                        donor_cache[ck] = obs_d["cameras"]["polar"]["rgb"].copy()
                    elif stream_key == "observation.images.camera3":
                        donor_cache[ck] = obs_d["cameras"]["global"]["rgb"].copy()
                    elif stream_key == ADAPTER_BATCH_KEY:
                        donor_cache[ck] = (
                            obs_d["cameras"]["polar"]["rgb"].copy()
                            if condition == "A2"
                            else obs_d["cameras"]["polar"]["pol_img"].copy()
                        )
                    else:
                        donor_cache[ck] = obs_d["cameras"]["polar"]["pol_img"].copy()
                return donor_cache[ck]

            for pose_idx, pose_entry in enumerate(poses_list):
                if int(num_shards) > 1 and (pose_idx % int(num_shards)) != int(shard_index):
                    continue
                pose_id = int(pose_entry.get("pose_seed", pose_idx))
                for mat in materials:
                    if (m_name, pose_id, mat) in completed_keys:
                        continue
                    r_seed = pose_id * 10 + MAT_SEED_OFFSET[mat] + int(rollout_seed_offset)
                    a4_donor = _get_donor_frame(pose_id, mat, "polar_pol") if need_a4_donor else None
                    iv_key = intervention_target_key or ADAPTER_BATCH_KEY
                    iv_donor = _get_donor_frame(pose_id, mat, iv_key) if need_iv_donor else None

                    want_vid = (m_name, pose_id, mat) in video_keys
                    vid_frames: list[np.ndarray] | None = [] if want_vid else None
                    raw = run_single_adapter_rollout(
                        env,
                        bundle,
                        pose_entry=pose_entry,
                        material=mat,
                        condition=condition,
                        max_steps=max_steps,
                        rollout_seed=r_seed,
                        mesh_name=m_name,
                        run_id=run_id,
                        instruction=instruction,
                        donor_polar_pol=a4_donor,
                        intervention=intervention,
                        intervention_target_key=intervention_target_key,
                        intervention_donor_img=iv_donor,
                        pol_noise_mult=pol_noise_mult,
                        record_frames=vid_frames,
                    )
                    if want_vid and vid_frames and export_videos_dir is not None:
                        vid_name = f"{run_id}_{m_name}_{mat}_seed{pose_id}_{raw['failure_type']}.mp4"
                        vid_path = write_mp4_frames(
                            vid_frames,
                            Path(export_videos_dir) / vid_name,
                            fps=int(round(env.pol_fps)),
                        )
                        exported_videos.append(str(vid_path))

                    rec: dict[str, Any] = {
                        "run_id": run_id,
                        "condition": condition,
                        "pose_id": pose_id,
                        "mesh": m_name,
                        "material": mat,
                        "success": bool(raw["success"]),
                        "grasp_attempt": bool(raw["grasp_attempt"]),
                        "steps_to_success": raw["time_to_success_steps"],
                        "failure_type": str(raw["failure_type"]),
                        "rollout_seed": int(r_seed),
                        "max_lift_m": float(raw["max_lift_m"]),
                        "steps_executed": int(raw["steps_executed"]),
                        "inference_ms_per_step": float(raw["inference_ms_per_step"]),
                    }
                    if analysis_id is not None:
                        rec["analysis_id"] = str(analysis_id)
                        rec["intervention"] = str(intervention)
                        rec["level"] = level if level is not None else (
                            intervention_target_key or ADAPTER_BATCH_KEY
                        )
                    append_rollout_record(result_jsonl, rec)
                    completed_keys.add((m_name, pose_id, mat))
                    new_rollouts += 1
                    if new_rollouts % 25 == 0:
                        el = time.perf_counter() - t0
                        print(
                            f"[eval_adapter:{run_id}] {len(completed_keys)}/{total_expected} "
                            f"({el / max(new_rollouts, 1):.2f} s/ro)",
                            flush=True,
                        )
        finally:
            env.close()

    elapsed = time.perf_counter() - t0
    return {
        "run_id": run_id,
        "condition": condition,
        "result_file": str(result_jsonl),
        "rollouts_done": len(completed_keys),
        "rollouts_expected": total_expected,
        "new_rollouts": new_rollouts,
        "seconds_per_rollout": round(elapsed / max(new_rollouts, 1), 3),
        "exported_videos": exported_videos,
    }


def paired_bootstrap_and_holm(
    records_by_cond: dict[str, list[dict[str, Any]]],
    comparisons: list[dict[str, str]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Compute paired pose-bootstrap 95% CIs + two-sided p-values + Holm-Bonferroni correction.

    Note: Pose bootstrap resamples over the 100 paired poses (50/mesh x 2 meshes) and ignores
    training-seed variance (single seed 0); always state this caveat in reports.
    """
    rng = np.random.default_rng(int(seed))
    results: list[dict[str, Any]] = []

    for comp in comparisons:
        ca, cb, mat = str(comp["a"]), str(comp["b"]), str(comp["material"])
        map_a = {(r["mesh"], int(r["pose_id"])): int(bool(r["success"])) for r in records_by_cond[ca] if r["material"] == mat}
        map_b = {(r["mesh"], int(r["pose_id"])): int(bool(r["success"])) for r in records_by_cond[cb] if r["material"] == mat}
        keys = sorted(set(map_a) & set(map_b))
        xa = np.array([map_a[k] for k in keys], dtype=np.float64)
        xb = np.array([map_b[k] for k in keys], dtype=np.float64)
        diffs = xa - xb
        n = len(diffs)
        obs_diff = float(np.mean(diffs))
        idx = rng.integers(0, n, size=(int(n_resamples), n))
        boot_means = diffs[idx].mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
        # Two-sided paired bootstrap p-value
        p_raw = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
        p_raw = min(1.0, max(p_raw, 1.0 / (int(n_resamples) + 1)))
        results.append(
            {
                "comparison": f"{ca} - {cb}",
                "a": ca,
                "b": cb,
                "material": mat,
                "n_poses": n,
                "rate_a": round(float(np.mean(xa)), 4),
                "rate_b": round(float(np.mean(xb)), 4),
                "delta_pp": round(100.0 * obs_diff, 2),
                "ci95_lo_pp": round(100.0 * float(ci_lo), 2),
                "ci95_hi_pp": round(100.0 * float(ci_hi), 2),
                "p_raw": round(p_raw, 5),
            }
        )

    # Holm-Bonferroni step-down adjustment across the primary comparison family
    m = len(results)
    order = sorted(range(m), key=lambda i: results[i]["p_raw"])
    running_max = 0.0
    for rank, idx_r in enumerate(order):
        adj = min(1.0, results[idx_r]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        results[idx_r]["p_holm"] = round(running_max, 5)
        results[idx_r]["significant_holm"] = bool(running_max < float(alpha))
    return results


def evaluate_adapter_run_parallel(
    *,
    num_workers: int = 4,
    run_id: str,
    condition: str,
    checkpoint_dir: str | Path,
    eval_poses_file: Path,
    result_jsonl: Path,
    repo_root: Path,
    analysis_id: str | None = None,
    intervention: str = "I0_none",
    intervention_target_key: str | None = None,
    pol_noise_mult: float = 1.0,
    level: str | float | None = None,
    rollout_seed_offset: int = 0,
    max_poses_per_mesh: int | None = None,
    export_videos_dir: Path | None = None,
    max_videos: int = 6,
) -> dict[str, Any]:
    """Run sharded parallel subprocess evaluation sharing one high-VRAM GPU (e.g. A100 80GB), then merge atomically."""
    import os
    import subprocess
    import sys

    if int(num_workers) <= 1:
        return evaluate_adapter_run(
            run_id=run_id,
            condition=condition,
            checkpoint_dir=checkpoint_dir,
            eval_poses_file=eval_poses_file,
            result_jsonl=result_jsonl,
            repo_root=repo_root,
            analysis_id=analysis_id,
            intervention=intervention,
            intervention_target_key=intervention_target_key,
            pol_noise_mult=pol_noise_mult,
            level=level,
            rollout_seed_offset=rollout_seed_offset,
            max_poses_per_mesh=max_poses_per_mesh,
            export_videos_dir=export_videos_dir,
            max_videos=max_videos,
        )

    result_jsonl = Path(result_jsonl)
    result_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    shard_files: list[Path] = []
    procs: list[subprocess.Popen[Any]] = []
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    for s_idx in range(int(num_workers)):
        sf = result_jsonl.with_name(f"{result_jsonl.stem}.shard{s_idx}.jsonl")
        shard_files.append(sf)
        cmd = [
            sys.executable,
            "-m",
            "polgrasp.adapter.eval_adapter",
            "--run-id", str(run_id),
            "--condition", str(condition),
            "--checkpoint-dir", str(checkpoint_dir),
            "--eval-poses-file", str(eval_poses_file),
            "--result-jsonl", str(sf),
            "--existing-jsonl", str(result_jsonl),
            "--repo-root", str(repo_root),
            "--intervention", str(intervention),
            "--pol-noise-mult", str(pol_noise_mult),
            "--rollout-seed-offset", str(rollout_seed_offset),
            "--shard-index", str(s_idx),
            "--num-shards", str(int(num_workers)),
        ]
        if analysis_id is not None:
            cmd += ["--analysis-id", str(analysis_id)]
        if intervention_target_key is not None:
            cmd += ["--intervention-target-key", str(intervention_target_key)]
        if level is not None:
            cmd += ["--level", str(level)]
        if max_poses_per_mesh is not None:
            cmd += ["--max-poses-per-mesh", str(int(max_poses_per_mesh))]
        if s_idx == 0 and export_videos_dir is not None and int(max_videos) > 0:
            cmd += ["--export-videos-dir", str(export_videos_dir), "--max-videos", str(int(max_videos))]
        procs.append(subprocess.Popen(cmd, env=env))

    rcs = [p.wait() for p in procs]
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"Parallel eval shards failed for {run_id}: exit codes={rcs}")

    # Merge existing + all shard JSONLs deduplicating by (mesh, pose_id, material) in canonical order
    merged: dict[tuple[str, int, str], dict[str, Any]] = {}
    for src in [result_jsonl, *shard_files]:
        if src.is_file():
            for ln in src.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                key = (str(rec["mesh"]), int(rec["pose_id"]), str(rec["material"]))
                merged[key] = rec

    ordered_keys = sorted(merged.keys(), key=lambda k: (k[0], k[1], MAT_SEED_OFFSET.get(k[2], 9)))
    tmp_out = result_jsonl.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as fh:
        for k in ordered_keys:
            fh.write(json.dumps(merged[k]) + "\n")
    tmp_out.replace(result_jsonl)
    for sf in shard_files:
        sf.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    return {
        "run_id": run_id,
        "condition": condition,
        "result_file": str(result_jsonl),
        "rollouts_done": len(ordered_keys),
        "elapsed_sec": round(elapsed, 2),
        "effective_seconds_per_rollout": round(elapsed / max(len(ordered_keys), 1), 3),
        "num_workers": int(num_workers),
    }


def _cli() -> None:
    import argparse
    import os

    # Prevent Rust tokenizers / OpenMP / OpenBLAS thread thrashing when running multi-shard parallel eval
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    try:
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=2)
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--eval-poses-file", required=True)
    ap.add_argument("--result-jsonl", required=True)
    ap.add_argument("--existing-jsonl", default=None)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--analysis-id", default=None)
    ap.add_argument("--intervention", default="I0_none")
    ap.add_argument("--intervention-target-key", default=None)
    ap.add_argument("--pol-noise-mult", type=float, default=1.0)
    ap.add_argument("--level", default=None)
    ap.add_argument("--rollout-seed-offset", type=int, default=0)
    ap.add_argument("--max-poses-per-mesh", type=int, default=None)
    ap.add_argument("--export-videos-dir", default=None)
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    evaluate_adapter_run(
        run_id=args.run_id,
        condition=args.condition,
        checkpoint_dir=args.checkpoint_dir,
        eval_poses_file=Path(args.eval_poses_file),
        result_jsonl=Path(args.result_jsonl),
        existing_jsonl=Path(args.existing_jsonl) if args.existing_jsonl else None,
        repo_root=Path(args.repo_root),
        analysis_id=args.analysis_id,
        intervention=args.intervention,
        intervention_target_key=args.intervention_target_key,
        pol_noise_mult=args.pol_noise_mult,
        level=args.level,
        rollout_seed_offset=args.rollout_seed_offset,
        max_poses_per_mesh=args.max_poses_per_mesh,
        export_videos_dir=Path(args.export_videos_dir) if args.export_videos_dir else None,
        max_videos=args.max_videos,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    _cli()
