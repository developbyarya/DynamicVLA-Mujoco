"""Plan C (SmolVLA) closed-loop MuJoCo evaluation & per-group action error diagnostics.

Reuses the exact `PolSimEnv`, `eval_poses.json` (300 rollouts/run), success rule
(>= 10 cm lift held for 1 s), automatic failure labeling, and JSONL schema from Plan B so
ACT, Diffusion Policy, and SmolVLA numbers sit side-by-side in one table.

Features:
  - Loads SmolVLA (`lerobot/smolvla_base` or fine-tuned checkpoint) with its saved
    `policy_preprocessor.json` and `policy_postprocessor.json` via `make_pre_post_processors`.
  - Applies fixed camera mapping (`wrist -> camera1`, `polar -> camera2`, `global -> camera3`)
    and fixed instruction string (`"pick up the object"`).
  - Supports all four Plan C conditions identically to training:
      V1  : polar RGB
      V3a : polar_pol raw channels [DoLP, 0.5*sin2t+0.5, 0.5*cos2t+0.5]
      V3b : encode_pol_hsv_rgb(polar_pol, polar_rgb)
      V5  : pre-rendered donor polar_pol from a DIFFERENT pose seed (`donor_idx != pose_idx`)
  - Records per-rollout inference latency (`inference_ms_per_step`) and exports up to
    `max_videos` stratified 2x2 HUD MP4 videos (never all rollouts).
  - Computes per-group action error (`arm_joints [0..6]` vs `gripper [7]`) on held-out
    validation frames (`arXiv 2606.00253` diagnostic recommended in Plan C).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from polgrasp.eval import (
    MATERIALS,
    append_rollout_record,
    load_completed_rollout_keys,
)
from polgrasp.manifest import Manifest
from polgrasp.video import compose_rollout_frame, select_video_sample_keys, write_mp4_frames
from polgrasp.vla_data import (
    VLA_CONDITION_SPECS,
    VLA_INSTRUCTION_DEFAULT,
    encode_pol_hsv_rgb,
)


def load_smolvla_bundle(checkpoint_or_repo: str | Path) -> tuple[Any, Any, Any, Any]:
    """Load SmolVLAPolicy + LeRobot 0.7.0 pre/postprocessors once per evaluation job."""
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    src = Path(checkpoint_or_repo)
    if src.is_dir() and (src / "pretrained_model").is_dir():
        pretrained = str(src / "pretrained_model")
    else:
        pretrained = str(checkpoint_or_repo)

    policy = SmolVLAPolicy.from_pretrained(pretrained)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=pretrained,
    )
    return policy, preprocessor, postprocessor, device


def build_vla_obs_from_pol_env(
    obs: dict[str, Any],
    condition: str,
    *,
    instruction: str = VLA_INSTRUCTION_DEFAULT,
    donor_polar_pol: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert `PolSimEnv.get_pol_observation()` dict into SmolVLA camera1/camera2/camera3 input."""
    cond = str(condition).strip()
    if cond not in VLA_CONDITION_SPECS:
        raise ValueError(f"Unknown Plan C VLA condition: {condition!r}")
    cams = obs["cameras"]
    wrist_rgb = cams["wrist"]["rgb"]
    global_rgb = cams["global"]["rgb"]

    if cond == "V1":
        polar_slot = cams["polar"]["rgb"]
    elif cond == "V3a":
        polar_slot = cams["polar"]["pol_img"]
    elif cond == "V3b":
        polar_slot = encode_pol_hsv_rgb(cams["polar"]["pol_img"], cams["polar"]["rgb"])
    elif cond == "V5":
        if donor_polar_pol is None:
            raise ValueError("V5 evaluation requires `donor_polar_pol` from a different pose seed.")
        polar_slot = donor_polar_pol
    else:
        raise ValueError(f"Unhandled VLA condition: {cond!r}")

    return {
        "observation.state": np.asarray(obs["observation.state"], dtype=np.float32),
        "observation.images.camera1": wrist_rgb,
        "observation.images.camera2": polar_slot,
        "observation.images.camera3": global_rgb,
        "task": str(instruction),
    }


def _to_smolvla_batch(vla_obs: dict[str, Any], device: Any) -> dict[str, Any]:
    """Convert numpy HWC uint8 images + 1D state + task string into a batched LeRobot dict."""
    import torch

    batch: dict[str, Any] = {}
    for k, v in vla_obs.items():
        if k == "task":
            batch[k] = str(v)
        elif k.startswith("observation.images."):
            arr = np.asarray(v)
            if arr.ndim == 3 and arr.shape[2] == 3:
                arr = np.transpose(arr, (2, 0, 1))
            t = torch.from_numpy(np.ascontiguousarray(arr)).float()
            if t.max() > 1.5:
                t = t / 255.0
            batch[k] = t.unsqueeze(0).to(device)
        else:
            t = torch.from_numpy(np.asarray(v, dtype=np.float32))
            if t.ndim == 1:
                t = t.unsqueeze(0)
            batch[k] = t.to(device)
    return batch


def run_single_vla_rollout(
    env: Any,
    bundle: tuple[Any, Any, Any, Any],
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
    record_frames: list[np.ndarray] | None = None,
    min_lift_m: float = 0.10,
    hold_duration_s: float = 1.0,
) -> dict[str, Any]:
    """Execute one closed-loop SmolVLA rollout in `PolSimEnv` (no resets/retries)."""
    import torch

    policy, preprocessor, postprocessor, device = bundle
    torch.manual_seed(int(rollout_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(rollout_seed))
    policy.reset()

    pose_seed = int(pose_entry["pose_seed"])
    p_arr = np.asarray(pose_entry["object_pose"], dtype=np.float64)
    env.reset_seed(pose_seed, material=material, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
    init_z = float(env.get_object_pose()[0][2])

    hold_steps_req = max(1, int(round(hold_duration_s * env.pol_fps)))
    consec_hold = 0
    time_to_success: int | None = None
    grasp_attempt = False
    ever_lifted = False
    had_collision = False
    max_lift_m = 0.0
    include_polar = (condition in ("V3a", "V3b")) or (record_frames is not None)
    infer_secs = 0.0
    n_steps_run = 0

    for step_i in range(int(max_steps)):
        obs = env.get_pol_observation(
            sensor_seed=rollout_seed * 10000 + step_i,
            include_polar=include_polar,
            step_idx=step_i,
        )
        vla_obs = build_vla_obs_from_pol_env(
            obs,
            condition,
            instruction=instruction,
            donor_polar_pol=donor_polar_pol,
        )
        t_inf0 = time.perf_counter()
        batch = _to_smolvla_batch(vla_obs, device)
        batch = preprocessor(batch)
        with torch.inference_mode():
            action_t = policy.select_action(batch)
        action_t = postprocessor(action_t)
        action = action_t.squeeze(0).detach().cpu().numpy().astype(np.float32).reshape(-1)
        if action.shape[0] < 8:
            # Zero-shot base checkpoint (e.g. 6-DoF SO-100) outputs fewer than 8 dims; zero-pad to Panda 8-D.
            action = np.pad(action, (0, 8 - action.shape[0]), mode="constant")
        else:
            action = action[:8]
        infer_secs += time.perf_counter() - t_inf0
        n_steps_run += 1

        env.step_control(action)
        obj_z = float(env.get_object_pose()[0][2])
        lift_m = obj_z - init_z
        max_lift_m = max(max_lift_m, lift_m)

        if record_frames is not None:
            cams = obs["cameras"]
            hdr = f"{run_id} ({condition}) | {mesh_name} ({material}) seed={pose_seed} | step={step_i:03d} | lift={lift_m*100:+.1f}cm"
            record_frames.append(
                compose_rollout_frame(
                    global_rgb=cams["global"]["rgb"],
                    polar_rgb=cams["polar"]["rgb"],
                    wrist_rgb=cams["wrist"]["rgb"],
                    polar_pol=vla_obs["observation.images.camera2"] if condition != "V1" else cams["polar"].get("pol_img"),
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


def evaluate_vla_run(
    manifest: Manifest,
    run_id: str,
    *,
    eval_poses_file: Path,
    results_dir: Path,
    repo_root: Path,
    checkpoint_or_repo: str | Path | None = None,
    instruction: str = VLA_INSTRUCTION_DEFAULT,
    time_limit_factor: float = 1.5,
    materials: tuple[str, ...] = MATERIALS,
    update_manifest: bool = True,
    export_videos_dir: Path | None = None,
    max_videos: int = 6,
    max_poses_per_mesh: int | None = None,
) -> dict[str, Any]:
    """Resumable closed-loop evaluation for a Plan C SmolVLA run (appends + fsyncs per rollout)."""
    from pol_env import PolSimEnv

    entry = manifest.get(run_id)
    ckpt = checkpoint_or_repo or entry.train.get("final_ckpt")
    if ckpt is None:
        raise FileNotFoundError(f"Checkpoint missing for {run_id}")

    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    median_steps = int(eval_data.get("median_expert_steps", 90))
    max_steps = max(40, int(round(median_steps * float(time_limit_factor))))

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_jsonl = results_dir / f"{run_id}.jsonl"

    trimmed_meshes: dict[str, Any] = {}
    for m_name, m_info in eval_data["meshes"].items():
        poses = list(m_info["poses"])
        if max_poses_per_mesh is not None:
            poses = poses[: int(max_poses_per_mesh)]
        trimmed_meshes[m_name] = {**m_info, "poses": poses}
    eval_view = {**eval_data, "meshes": trimmed_meshes}

    total_expected = sum(len(m["poses"]) for m in trimmed_meshes.values()) * len(materials)
    entry.eval["result_file"] = str(result_jsonl)
    entry.eval["rollouts_expected"] = int(total_expected)

    if update_manifest and entry.status == "trained":
        manifest.transition(run_id, "evaluating", save=True)

    completed_keys = load_completed_rollout_keys(result_jsonl)
    entry.eval["rollouts_done"] = len(completed_keys)
    if update_manifest:
        manifest.save()

    t0 = time.perf_counter()
    new_rollouts = 0
    bundle = load_smolvla_bundle(ckpt)
    video_keys = (
        select_video_sample_keys(eval_view, materials=materials, max_videos=int(max_videos))
        if export_videos_dir is not None and int(max_videos) > 0
        else set()
    )
    exported_videos: list[str] = []

    for m_name, m_info in trimmed_meshes.items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=float(m_info.get("scale", 1.0)))
        try:
            poses_list = list(m_info["poses"])
            v5_donor_pol: dict[tuple[int, str], np.ndarray] = {}
            if entry.condition == "V5" and len(poses_list) >= 2:
                for p_i, p_e in enumerate(poses_list):
                    p_seed = int(p_e.get("pose_seed", p_i))
                    p_arr = np.asarray(p_e["object_pose"], dtype=np.float64)
                    for mat in materials:
                        env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                        obs_init = env.get_pol_observation(
                            sensor_seed=p_seed * 10000 + {"matte": 1, "metal": 2, "glass": 3}[mat],
                            include_polar=True,
                            step_idx=0,
                        )
                        v5_donor_pol[(p_i, mat)] = obs_init["cameras"]["polar"]["pol_img"].copy()

            for pose_idx, pose_entry in enumerate(poses_list):
                pose_id = int(pose_entry.get("pose_seed", pose_idx))
                for mat in materials:
                    if (m_name, pose_id, mat) in completed_keys:
                        continue
                    r_seed = pose_id * 10 + {"matte": 1, "metal": 2, "glass": 3}[mat]
                    donor_img = None
                    if entry.condition == "V5" and len(poses_list) >= 2:
                        d_idx = (pose_idx + max(1, len(poses_list) // 3)) % len(poses_list)
                        if d_idx == pose_idx:
                            d_idx = (pose_idx + 1) % len(poses_list)
                        donor_img = v5_donor_pol[(d_idx, mat)]

                    want_vid = (m_name, pose_id, mat) in video_keys
                    vid_frames: list[np.ndarray] | None = [] if want_vid else None
                    raw = run_single_vla_rollout(
                        env,
                        bundle,
                        pose_entry=pose_entry,
                        material=mat,
                        condition=entry.condition,
                        max_steps=max_steps,
                        rollout_seed=r_seed,
                        mesh_name=m_name,
                        run_id=run_id,
                        instruction=instruction,
                        donor_polar_pol=donor_img,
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

                    rec = {
                        "run_id": run_id,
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
                    append_rollout_record(result_jsonl, rec)
                    completed_keys.add((m_name, pose_id, mat))
                    new_rollouts += 1
                    entry.eval["rollouts_done"] = len(completed_keys)
                    if new_rollouts % 15 == 0 and update_manifest:
                        manifest.save()
        finally:
            env.close()

    elapsed = time.perf_counter() - t0
    if update_manifest:
        entry.eval["rollouts_done"] = len(completed_keys)
        manifest.save()
        if len(completed_keys) >= total_expected and entry.status == "evaluating":
            manifest.transition(run_id, "done", base_dir=repo_root, save=True)

    return {
        "run_id": run_id,
        "result_file": str(result_jsonl),
        "rollouts_done": len(completed_keys),
        "rollouts_expected": total_expected,
        "new_rollouts": new_rollouts,
        "seconds_per_rollout": round(elapsed / max(new_rollouts, 1), 3),
        "exported_videos": exported_videos,
    }


def compute_per_group_action_error(
    checkpoint_or_repo: str | Path,
    view_dir: Path,
    condition: str,
    val_episode_ids: list[int],
    *,
    max_samples: int = 256,
    instruction: str = VLA_INSTRUCTION_DEFAULT,
) -> dict[str, float]:
    """Compute held-out arm [0..6] vs gripper [7] L1 & MSE error (Plan C diagnostic)."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from polgrasp.vla_data import build_vla_rename_map

    policy, preprocessor, postprocessor, device = load_smolvla_bundle(checkpoint_or_repo)
    ds = LeRobotDataset("local/polarimetric_grasp", root=str(view_dir), episodes=list(val_episode_ids))
    rename_map = build_vla_rename_map(condition)

    n_total = len(ds)
    stride = max(1, n_total // max(1, int(max_samples)))
    arm_l1, grip_l1, arm_sq, grip_sq = [], [], [], []

    for idx in range(0, n_total, stride):
        if len(arm_l1) >= max_samples:
            break
        sample = ds[idx]
        gt = np.asarray(sample["action"].numpy(), dtype=np.float32)[:8]
        batch: dict[str, Any] = {
            "observation.state": sample["observation.state"].unsqueeze(0).to(device),
            "task": str(sample.get("task") or instruction),
        }
        for src_k, dst_k in rename_map.items():
            img = sample[src_k]
            if img.ndim == 3:
                img = img.unsqueeze(0)
            batch[dst_k] = img.to(device)
        policy.reset()
        batch = preprocessor(batch)
        with torch.inference_mode():
            pred_t = policy.select_action(batch)
        pred_t = postprocessor(pred_t)
        pred = pred_t.squeeze(0).detach().cpu().numpy().astype(np.float32)[:8]

        diff = pred - gt
        arm_l1.append(float(np.mean(np.abs(diff[:7]))))
        grip_l1.append(float(np.abs(diff[7])))
        arm_sq.append(float(np.mean(diff[:7] ** 2)))
        grip_sq.append(float(diff[7] ** 2))

    return {
        "n_frames": int(len(arm_l1)),
        "arm_l1": round(float(np.mean(arm_l1)), 5) if arm_l1 else 0.0,
        "gripper_l1": round(float(np.mean(grip_l1)), 5) if grip_l1 else 0.0,
        "arm_mse": round(float(np.mean(arm_sq)), 6) if arm_sq else 0.0,
        "gripper_mse": round(float(np.mean(grip_sq)), 6) if grip_sq else 0.0,
    }
