"""Resumable closed-loop MuJoCo evaluation for Plan B (`03_eval` and `01_pilot`).

Enforces Plan B evaluation rules:
  - Uses the exact same `PolSimEnv` and observation pipeline that produced the dataset
    (Fresnel polarization proxy, DoFP sensor noise, depth corruption).
  - Evaluates ONLY the final checkpoint of each run (never intermediate checkpoints for main grid).
  - Appends one JSONL line per rollout immediately with flush + fsync, so a Colab disconnect
    loses at most one rollout.
  - Resumes seamlessly from existing `results/<run_id>.jsonl`, skipping already completed
    `(mesh, pose_id, material)` rollouts.
  - Exact Plan B JSONL fields:
    `run_id, pose_id, mesh, material, success, grasp_attempt, steps_to_success, failure_type, rollout_seed`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from polgrasp.manifest import Manifest, RunEntry
from polgrasp.video import compose_rollout_frame, select_video_sample_keys, write_mp4_frames

MATERIALS: tuple[str, ...] = ("matte", "metal", "glass")
REQUIRED_ROLLOUT_FIELDS: tuple[str, ...] = (
    "run_id",
    "pose_id",
    "mesh",
    "material",
    "success",
    "grasp_attempt",
    "steps_to_success",
    "failure_type",
    "rollout_seed",
)


def load_completed_rollout_keys(result_jsonl: Path) -> set[tuple[str, int, str]]:
    """Return completed `(mesh, pose_id, material)` keys already written to `result_jsonl`."""
    done: set[tuple[str, int, str]] = set()
    p = Path(result_jsonl)
    if not p.is_file():
        return done
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            done.add((str(rec["mesh"]), int(rec["pose_id"]), str(rec["material"])))
        except (json.JSONDecodeError, KeyError, ValueError):
            # Ignore a partial trailing line if disconnect happened mid-write
            continue
    return done


def append_rollout_record(result_jsonl: Path, record: dict[str, Any]) -> None:
    """Append one validated rollout record to `result_jsonl` with flush + fsync."""
    for field in REQUIRED_ROLLOUT_FIELDS:
        if field not in record:
            raise ValueError(f"Rollout record missing required field {field!r}")
    result_jsonl = Path(result_jsonl)
    result_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with result_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def build_val_poses_from_labels(
    labels_file: Path,
    splits_file: Path,
    experiment_config: Path,
    out_file: Path,
) -> Path:
    """Construct validation-split pose file for `01_pilot` (NEVER uses test poses)."""
    import yaml

    exp_cfg = yaml.safe_load(Path(experiment_config).read_text(encoding="utf-8")) or {}
    mesh_dirs = {str(m["name"]): str(m["dir"]) for m in (exp_cfg.get("meshes") or [])}
    mesh_scales = {str(m["name"]): float(m.get("scale", 1.0)) for m in (exp_cfg.get("meshes") or [])}
    splits = json.loads(Path(splits_file).read_text(encoding="utf-8"))
    val_seeds_by_mesh = splits["by_mesh"]["val"]

    # Collect unique (mesh, seed) pose records from episodes.jsonl
    pose_by_mesh_seed: dict[tuple[str, int], dict[str, Any]] = {}
    lengths: list[int] = []
    for ln in Path(labels_file).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        lengths.append(int(rec.get("n_frames", 90)))
        key = (str(rec["mesh"]), int(rec["seed"]))
        if key not in pose_by_mesh_seed:
            pose_by_mesh_seed[key] = rec

    out_data: dict[str, Any] = {
        "split": "val",
        "median_expert_steps": int(np.median(lengths)) if lengths else 90,
        "meshes": {},
    }
    for m_name, seeds in val_seeds_by_mesh.items():
        poses = []
        for s in sorted(int(v) for v in seeds):
            rec = pose_by_mesh_seed[(m_name, s)]
            poses.append(
                {
                    "pose_seed": s,
                    "object_pose": rec["object_pose"],
                    "lighting_params": rec.get("lighting_params"),
                    "expert_steps": int(rec.get("n_frames", 90)),
                }
            )
        out_data["meshes"][m_name] = {
            "mesh_dir": mesh_dirs[m_name],
            "scale": mesh_scales.get(m_name, 1.0),
            "poses": poses,
        }

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    return out_file


def _load_planb_act_bundle(checkpoint_dir: Path) -> tuple[Any, Any, Any, Any]:
    """Load ACTPolicy or DiffusionPolicy + LeRobot 0.7.0 pre/postprocessors once."""
    import torch
    from lerobot.policies.factory import make_pre_post_processors

    ckpt = Path(checkpoint_dir)
    if (ckpt / "pretrained_model").is_dir():
        ckpt = ckpt / "pretrained_model"

    cfg_path = ckpt / "config.json"
    p_type = "act"
    if cfg_path.is_file():
        p_type = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("type", "act")).lower()

    if p_type == "diffusion":
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        policy = DiffusionPolicy.from_pretrained(str(ckpt))
    else:
        from lerobot.policies.act.modeling_act import ACTPolicy

        policy = ACTPolicy.from_pretrained(str(ckpt))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt),
    )
    return policy, preprocessor, postprocessor, device


def _make_planb_policy_fn(
    checkpoint_dir: Path,
    condition: str,
    rollout_seed: int,
    *,
    loaded_bundle: tuple[Any, Any, Any, Any] | None = None,
) -> Callable[[dict[str, np.ndarray], int], np.ndarray]:
    """Build per-rollout inference closure using LeRobot pre/postprocessors and deterministic seed."""
    import torch

    torch.manual_seed(int(rollout_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(rollout_seed))

    if loaded_bundle is not None:
        policy, preprocessor, postprocessor, _device = loaded_bundle
    else:
        policy, preprocessor, postprocessor, _device = _load_planb_act_bundle(checkpoint_dir)

    policy.reset()

    def _act(pol_obs: dict[str, np.ndarray], _step: int) -> np.ndarray:
        batch: dict[str, Any] = {}
        if condition == "S":
            st = np.asarray(pol_obs["observation.state"], dtype=np.float32).reshape(-1)
            env_st = np.asarray(pol_obs["observation.object_pose"], dtype=np.float32).reshape(-1)
            # Match policy's expected environment_state dim (7-D pose or 9-D pose + 2-D mesh 1-hot)
            env_feat = policy.config.input_features.get("observation.environment_state")
            expected_dim = int(env_feat.shape[0]) if env_feat is not None else env_st.size
            if expected_dim == 9 and env_st.size == 7:
                mesh_oh = np.asarray(pol_obs.get("mesh_one_hot", [1.0, 0.0]), dtype=np.float32)
                env_st = np.concatenate([env_st, mesh_oh], axis=0)
            batch["observation.state"] = torch.from_numpy(st).float()
            batch["observation.environment_state"] = torch.from_numpy(env_st).float()
        else:
            for k, v in pol_obs.items():
                t = torch.from_numpy(np.asarray(v))
                if k.startswith("observation.images."):
                    # (H, W, C) uint8 -> (C, H, W) float32 [0..1]
                    t = t.permute(2, 0, 1).float().div(255.0)
                else:
                    t = t.float()
                batch[k] = t
        pre_batch = preprocessor(batch)
        with torch.inference_mode():
            raw_act = policy.select_action(pre_batch)
        unnorm_act = postprocessor(raw_act)
        if hasattr(unnorm_act, "detach"):
            arr = unnorm_act.detach().cpu().numpy()
        else:
            arr = np.asarray(unnorm_act)
        return arr.reshape(-1).astype(np.float32)

    return _act


def _run_oracle_s_rollout_fast(
    env: Any,
    policy_fn: Callable[[dict[str, np.ndarray], int], np.ndarray],
    *,
    pose_entry: dict[str, Any],
    material: str,
    max_steps: int,
    mesh_name: str = "",
    min_lift_m: float = 0.10,
    hold_duration_s: float = 1.0,
    record_frames: list[np.ndarray] | None = None,
    video_run_id: str = "act_S",
) -> dict[str, Any]:
    """Fast state-only rollout for Oracle S (optional RGB video capture only when requested)."""
    pose_seed = int(pose_entry["pose_seed"])
    p_arr = np.asarray(pose_entry["object_pose"], dtype=np.float64)
    env.reset_seed(pose_seed, material=material, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
    init_z = float(env.get_object_pose()[0][2])
    mesh_oh = np.array([1.0, 0.0] if "bottle" in str(mesh_name) else [0.0, 1.0], dtype=np.float32)

    hold_steps_req = max(1, int(round(hold_duration_s * env.pol_fps)))
    consec_hold = 0
    time_to_success: int | None = None
    grasp_attempt = False
    ever_lifted = False
    had_collision = False
    max_lift_m = 0.0

    for step_i in range(int(max_steps)):
        base_obs = env.get_observation(cameras=[], step_idx=step_i)
        st = base_obs["state"]
        state_vec = np.concatenate([st["joint_pos"], np.array([st["gripper_pos"]], dtype=np.float32)]).astype(np.float32)
        obj_pos, obj_quat = env.get_object_pose()
        pol_obs = {
            "observation.state": state_vec,
            "observation.object_pose": np.concatenate([obj_pos, obj_quat]).astype(np.float32),
            "mesh_one_hot": mesh_oh,
        }
        action = np.asarray(policy_fn(pol_obs, step_i), dtype=np.float32).reshape(8)
        env.step_control(action)

        obj_z = float(env.get_object_pose()[0][2])
        lift_m = obj_z - init_z
        max_lift_m = max(max_lift_m, lift_m)

        if record_frames is not None:
            g_rgb, _ = env.render_rgbd(camera=env.pol_cam_names["global"], width=env.pol_width, height=env.pol_height)
            p_rgb, _ = env.render_rgbd(camera=env.pol_cam_names["polar"], width=env.pol_width, height=env.pol_height)
            w_rgb, _ = env.render_rgbd(camera=env.pol_cam_names["wrist"], width=env.pol_width, height=env.pol_height)
            hdr = f"{video_run_id} | {mesh_name} ({material}) seed={pose_seed} | step={step_i:03d} | lift={lift_m*100:+.1f}cm"
            record_frames.append(
                compose_rollout_frame(
                    global_rgb=g_rgb,
                    polar_rgb=p_rgb,
                    wrist_rgb=w_rgb,
                    polar_pol=None,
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
        "condition": "S",
        "success": bool(success),
        "grasp_attempt": bool(grasp_attempt),
        "time_to_success_steps": time_to_success,
        "failure_type": failure_type,
        "max_lift_m": float(max_lift_m),
        "steps_executed": int(step_i + 1),
    }


def _run_visual_rollout_with_video(
    env: Any,
    policy_fn: Callable[[dict[str, np.ndarray], int], np.ndarray],
    *,
    pose_entry: dict[str, Any],
    material: str,
    condition: str,
    max_steps: int,
    rollout_seed: int,
    mesh_name: str,
    video_run_id: str,
    record_frames: list[np.ndarray],
    min_lift_m: float = 0.10,
    hold_duration_s: float = 1.0,
    depth_max_m: float = 2.0,
) -> dict[str, Any]:
    """Run visual closed-loop rollout while recording a 2x2 HUD video frame per step."""
    from train.condition_views import CONDITION_SPECS
    from train.eval_policy import _build_policy_obs_dict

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
    include_polar = "observation.images.polar_pol" in CONDITION_SPECS[condition]["image_keys"]

    for step_i in range(int(max_steps)):
        obs = env.get_pol_observation(
            sensor_seed=rollout_seed * 10000 + step_i,
            include_polar=True,  # render polar_pol for the 2x2 inspection video
            step_idx=step_i,
        )
        pol_obs = _build_policy_obs_dict(obs, condition, depth_max_m=depth_max_m)
        action = np.asarray(policy_fn(pol_obs, step_i), dtype=np.float32).reshape(8)
        env.step_control(action)

        obj_z = float(env.get_object_pose()[0][2])
        lift_m = obj_z - init_z
        max_lift_m = max(max_lift_m, lift_m)

        cams = obs["cameras"]
        hdr = f"{video_run_id} ({condition}) | {mesh_name} ({material}) seed={pose_seed} | step={step_i:03d} | lift={lift_m*100:+.1f}cm"
        record_frames.append(
            compose_rollout_frame(
                global_rgb=cams["global"]["rgb"],
                polar_rgb=cams["polar"]["rgb"],
                wrist_rgb=cams["wrist"]["rgb"],
                polar_pol=cams["polar"].get("pol_img"),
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
        "steps_executed": int(step_i + 1),
    }


def evaluate_run(
    manifest: Manifest,
    run_id: str,
    *,
    eval_poses_file: Path,
    results_dir: Path,
    repo_root: Path,
    time_limit_factor: float = 1.5,
    materials: tuple[str, ...] = MATERIALS,
    checkpoint_override: Path | None = None,
    update_manifest: bool = True,
    export_videos_dir: Path | None = None,
    max_videos: int = 6,
) -> dict[str, Any]:
    """Evaluate a trained run in `PolSimEnv`, appending & fsyncing every rollout line immediately."""
    from pol_env import PolSimEnv
    from train.eval_policy import run_single_rollout

    entry = manifest.get(run_id)
    ckpt = checkpoint_override or (
        Path(entry.train["final_ckpt"]) if entry.train.get("final_ckpt") else None
    )
    if ckpt is None or not Path(ckpt).exists():
        raise FileNotFoundError(f"Final checkpoint missing for {run_id}: {ckpt}")

    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    median_steps = int(eval_data.get("median_expert_steps", 90))
    max_steps = max(40, int(round(median_steps * float(time_limit_factor))))

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_jsonl = results_dir / f"{run_id}.jsonl"

    total_expected = sum(len(m["poses"]) for m in eval_data["meshes"].values()) * len(materials)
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
    loaded_bundle = _load_planb_act_bundle(ckpt)
    video_keys = (
        select_video_sample_keys(eval_data, materials=materials, max_videos=int(max_videos))
        if export_videos_dir is not None and int(max_videos) > 0
        else set()
    )
    exported_videos: list[str] = []

    for m_name, m_info in eval_data["meshes"].items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        env = PolSimEnv(
            mesh_dir=m_dir,
            material="matte",
            object_scale=float(m_info.get("scale", 1.0)),
        )
        try:
            # For C5 (RGB + shuffled P), pre-render initial polar_pol per (pose_idx, mat)
            # so every evaluation rollout receives a polarization image from a DIFFERENT pose seed
            # (matching Plan B C5 training semantics: zero target-pose polarization signal).
            c5_donor_pol: dict[tuple[int, str], np.ndarray] = {}
            poses_list = list(m_info["poses"])
            if entry.condition == "C5" and len(poses_list) >= 2:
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
                        c5_donor_pol[(p_i, mat)] = obs_init["cameras"]["polar"]["pol_img"].copy()

            for pose_idx, pose_entry in enumerate(poses_list):
                pose_id = int(pose_entry.get("pose_seed", pose_idx))
                for mat in materials:
                    if (m_name, pose_id, mat) in completed_keys:
                        continue
                    r_seed = pose_id * 10 + {"matte": 1, "metal": 2, "glass": 3}[mat]
                    base_policy_fn = _make_planb_policy_fn(
                        ckpt, entry.condition, r_seed, loaded_bundle=loaded_bundle
                    )
                    if entry.condition == "C5" and len(poses_list) >= 2:
                        donor_idx = (pose_idx + max(1, len(poses_list) // 3)) % len(poses_list)
                        if donor_idx == pose_idx:
                            donor_idx = (pose_idx + 1) % len(poses_list)
                        donor_img = c5_donor_pol[(donor_idx, mat)]

                        def _c5_wrapped(obs_dict: dict[str, np.ndarray], step_i: int, _fn=base_policy_fn, _img=donor_img) -> np.ndarray:
                            patched = dict(obs_dict)
                            patched["observation.images.polar_pol"] = _img
                            return _fn(patched, step_i)

                        policy_fn = _c5_wrapped
                    else:
                        policy_fn = base_policy_fn
                    want_vid = (m_name, pose_id, mat) in video_keys
                    vid_frames: list[np.ndarray] | None = [] if want_vid else None
                    if entry.condition == "S":
                        raw = _run_oracle_s_rollout_fast(
                            env,
                            policy_fn,
                            pose_entry=pose_entry,
                            material=mat,
                            max_steps=max_steps,
                            mesh_name=m_name,
                            record_frames=vid_frames,
                            video_run_id=run_id,
                        )
                    elif want_vid and vid_frames is not None:
                        raw = _run_visual_rollout_with_video(
                            env,
                            policy_fn,
                            pose_entry=pose_entry,
                            material=mat,
                            condition=entry.condition,
                            max_steps=max_steps,
                            rollout_seed=r_seed,
                            mesh_name=m_name,
                            video_run_id=run_id,
                            record_frames=vid_frames,
                        )
                    else:
                        raw = run_single_rollout(
                            env,
                            policy_fn,
                            pose_entry=pose_entry,
                            material=mat,
                            condition=entry.condition,
                            max_steps=max_steps,
                            rollout_seed=r_seed,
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


def evaluate_pending(
    manifest_path: Path,
    *,
    eval_poses_file: Path,
    results_dir: Path,
    repo_root: Path,
    phases: tuple[str, ...] = ("main",),
    seeds: tuple[int, ...] | None = None,
    export_videos_dir: Path | None = None,
    max_videos_per_run: int = 6,
) -> list[dict[str, Any]]:
    """Main entry point for `03_eval.ipynb`: reset interrupted evals, then evaluate all `trained` runs."""
    manifest = Manifest.load(manifest_path)
    reset_info = manifest.reset_interrupted_runs(phases=phases, save=True)
    if reset_info["evaluating_to_trained"]:
        print(f"[eval] Reset interrupted evaluations to trained: {reset_info['evaluating_to_trained']}")

    summaries: list[dict[str, Any]] = []
    while True:
        entry = manifest.next_run(status="trained", phases=phases, seeds=seeds)
        if entry is None:
            print("[eval] No more trained runs pending evaluation.")
            break
        print(f"\n[eval] === Evaluating {entry.run_id} (cond={entry.condition}, seed={entry.seed}) ===")
        res = evaluate_run(
            manifest,
            entry.run_id,
            eval_poses_file=eval_poses_file,
            results_dir=results_dir,
            repo_root=repo_root,
            update_manifest=True,
            export_videos_dir=export_videos_dir,
            max_videos=max_videos_per_run,
        )
        summaries.append(res)
        print(f"[eval] Done {entry.run_id}: {res['rollouts_done']}/{res['rollouts_expected']} rollouts")
    return summaries


def run_smoke_rollout(
    experiment_config: Path,
    *,
    repo_root: Path,
    max_steps: int = 30,
) -> dict[str, Any]:
    """T3 smoke test: run 1 closed-loop rollout in `PolSimEnv` with a scripted home-hold policy."""
    import yaml
    from pol_env import PolSimEnv
    from train.eval_policy import run_single_rollout

    exp_cfg = yaml.safe_load(Path(experiment_config).read_text(encoding="utf-8")) or {}
    m0 = exp_cfg["meshes"][0]
    m_dir = Path(m0["dir"])
    if not m_dir.is_absolute():
        m_dir = (Path(repo_root) / m_dir).resolve()

    t0 = time.perf_counter()
    env = PolSimEnv(mesh_dir=m_dir, material="glass", object_scale=float(m0.get("scale", 1.0)))
    try:
        meta = env.reset_seed(99999, material="glass", settle=True)
        pose_entry = {"pose_seed": 99999, "object_pose": meta["object_pose"]}
        home_act = np.concatenate([env.arm_home, [0.0]]).astype(np.float32)

        rec = run_single_rollout(
            env,
            lambda _obs, _step: home_act,
            pose_entry=pose_entry,
            material="glass",
            condition="C4",
            max_steps=max_steps,
            rollout_seed=99999,
        )
    finally:
        env.close()

    elapsed = time.perf_counter() - t0
    return {
        "ok": True,
        "mesh": m0["name"],
        "elapsed_seconds": round(elapsed, 3),
        "seconds_per_step": round(elapsed / max(rec["steps_executed"], 1), 4),
        "rollout": rec,
    }
