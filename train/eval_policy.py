#!/usr/bin/env python3
"""Training Plan Tahap T2: Closed-loop Evaluation Harness di `PolSimEnv`.

Fitur utama sesuai rencana:
  - Evaluasi berjalan di `PolSimEnv` yang SAMA dengan pipeline observasi identik
    (proxy polarisasi Fresnel + sensor DoFP + korupsi depth — tidak pernah lebih bersih).
  - Pose evaluasi tetap (50 pose layak per mesh yang lolos verifikasi expert 5/5 dan tidak
    ada di train/val), dijalankan pada semua 3 material -> 2 x 50 x 3 = 300 rollout per run.
  - Batas waktu 1.5x panjang median episode expert, tanpa reset/retry.
  - Seed rollout deterministik (termasuk denoising Diffusion Policy).
  - Kriteria sukses keras identik dataset: objek terangkat >= 10 cm dan ditahan 1 detik.
  - Pelabelan kegagalan otomatis: `success`, `miss`, `slip`, `collision`, `timeout`,
    serta `grasp_attempt` dan `time_to_success_steps`.
  - Mode sanity check T2: `--policy-kind expert_replay` (harus ~100%) dan `--policy-kind random` (~0%).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from depth_corruption import depth_to_policy_rgb
from expert import ExpertConfig, load_validated_mesh, plan_verified_grasp
from pol_env import PolSimEnv
from train.condition_views import CONDITION_SPECS


def generate_fixed_eval_poses(
    experiment_config: Path = PROJECT_ROOT / "config" / "experiment.yaml",
    *,
    poses_per_mesh: int = 50,
    eval_base_seed: int = 90000,
    out_file: Path = PROJECT_ROOT / "data" / "labels" / "eval_poses.json",
    mesh_override: list[str] | None = None,
    require_watertight: bool = True,
) -> dict[str, Any]:
    """Bangkitkan pose evaluasi tetap yang terverifikasi layak 5/5 oleh expert & terpisah dari train/val."""
    exp_cfg = yaml.safe_load(experiment_config.read_text(encoding="utf-8")) or {}
    expert_cfg = ExpertConfig.from_experiment_yaml(exp_cfg)
    expert_cfg.require_watertight = bool(require_watertight)

    if mesh_override:
        mesh_entries = [{"name": Path(m).name, "dir": m} for m in mesh_override]
    else:
        mesh_entries = list(exp_cfg.get("meshes") or [])

    eval_data: dict[str, Any] = {"poses_per_mesh": int(poses_per_mesh), "meshes": {}}
    all_expert_lengths: list[int] = []

    for m_idx, m_entry in enumerate(mesh_entries):
        m_name = str(m_entry["name"])
        m_dir = Path(m_entry["dir"])
        if not m_dir.is_absolute():
            m_dir = (PROJECT_ROOT / m_dir).resolve()
        scale = float(m_entry.get("scale", 1.0))

        mesh, com_obj, _, _ = load_validated_mesh(m_dir, scale=scale, require_watertight=require_watertight)
        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=scale, seed=eval_base_seed + m_idx * 10000)

        accepted: list[dict[str, Any]] = []
        seed_cursor = eval_base_seed + m_idx * 10000
        try:
            for _ in range(max(poses_per_mesh * 6, 30)):
                if len(accepted) >= poses_per_mesh:
                    break
                s = seed_cursor
                seed_cursor += 1
                meta = env.reset_seed(s, material="matte", settle=True)
                plan = plan_verified_grasp(env, mesh, com_obj, s, expert_cfg)
                if not plan.success or plan.actions is None:
                    continue
                all_expert_lengths.append(len(plan.actions))
                accepted.append(
                    {
                        "pose_seed": int(s),
                        "object_pose": meta["object_pose"],
                        "lighting_params": meta["lighting_params"],
                        "expert_steps": int(len(plan.actions)),
                        "expert_actions": plan.actions.tolist(),
                    }
                )
                print(f"[eval_poses] {m_name}: {len(accepted)}/{poses_per_mesh} (seed={s})")
        finally:
            env.close()

        eval_data["meshes"][m_name] = {
            "mesh_dir": str(m_dir),
            "scale": scale,
            "poses": accepted,
        }

    eval_data["median_expert_steps"] = int(np.median(all_expert_lengths)) if all_expert_lengths else 150
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(eval_data, indent=2) + "\n", encoding="utf-8")
    print(f"[eval_poses] Disimpan ke {out_file} (median_expert_steps={eval_data['median_expert_steps']})")
    return eval_data


def _build_policy_obs_dict(obs: dict[str, Any], condition: str, depth_max_m: float = 2.0) -> dict[str, np.ndarray]:
    """Konversi observasi `PolSimEnv` menjadi dict input kebijakan sesuai kondisi S / C1..C5."""
    spec = CONDITION_SPECS[condition]
    out: dict[str, np.ndarray] = {}
    for sk in spec["state_keys"]:
        if sk == "observation.object_pose":
            assert condition == "S"
            out[sk] = obs["object_pose"].astype(np.float32)
        else:
            out[sk] = obs["observation.state"].astype(np.float32)

    cams = obs["cameras"]
    img_map = {
        "observation.images.wrist_rgb": lambda: cams["wrist"]["rgb"],
        "observation.images.wrist_depth": lambda: depth_to_policy_rgb(cams["wrist"]["depth_sensor"], depth_max_m),
        "observation.images.polar_rgb": lambda: cams["polar"]["rgb"],
        "observation.images.polar_pol": lambda: cams["polar"]["pol_img"],
        "observation.images.polar_depth": lambda: depth_to_policy_rgb(cams["polar"]["depth_sensor"], depth_max_m),
        "observation.images.global_rgb": lambda: cams["global"]["rgb"],
        "observation.images.global_depth": lambda: depth_to_policy_rgb(cams["global"]["depth_sensor"], depth_max_m),
    }
    for ik in spec["image_keys"]:
        out[ik] = img_map[ik]()
    return out


def run_single_rollout(
    env: PolSimEnv,
    policy_fn: Callable[[dict[str, np.ndarray], int], np.ndarray],
    *,
    pose_entry: dict[str, Any],
    material: str,
    condition: str,
    max_steps: int,
    min_lift_m: float = 0.10,
    hold_duration_s: float = 1.0,
    depth_max_m: float = 2.0,
    rollout_seed: int = 0,
) -> dict[str, Any]:
    """Jalankan 1 rollout tertutup tanpa reset/retry dengan pelabelan kegagalan otomatis."""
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
            include_polar=include_polar,
            step_idx=step_i,
        )
        pol_obs = _build_policy_obs_dict(obs, condition, depth_max_m=depth_max_m)
        action = np.asarray(policy_fn(pol_obs, step_i), dtype=np.float32).reshape(8)
        env.step_control(action)

        obj_z = float(env.get_object_pose()[0][2])
        lift_m = obj_z - init_z
        max_lift_m = max(max_lift_m, lift_m)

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


def make_lerobot_policy_fn(checkpoint_dir: Path, condition: str, rollout_seed: int) -> Callable[[dict[str, np.ndarray], int], np.ndarray]:
    """Muat checkpoint ACT atau Diffusion Policy LeRobot dengan seed deterministik per rollout."""
    import torch

    torch.manual_seed(int(rollout_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(rollout_seed))

    policy = None
    for mod_name, cls_name in (
        ("lerobot.policies.factory", "make_policy"),
        ("lerobot.policies.act.modeling_act", "ACTPolicy"),
        ("lerobot.policies.diffusion.modeling_diffusion", "DiffusionPolicy"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            obj = getattr(mod, cls_name)
            if hasattr(obj, "from_pretrained"):
                try:
                    policy = obj.from_pretrained(str(checkpoint_dir))
                    break
                except Exception:
                    continue
        except ImportError:
            continue
    if policy is None:
        raise RuntimeError(f"Gagal memuat kebijakan LeRobot dari {checkpoint_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    policy.eval()
    policy.reset()

    def _act(pol_obs: dict[str, np.ndarray], _step: int) -> np.ndarray:
        batch: dict[str, Any] = {}
        for k, v in pol_obs.items():
            t = torch.from_numpy(np.asarray(v))
            if k.startswith("observation.images."):
                # (H, W, C) uint8 -> (1, C, H, W) float32 [0..1]
                t = t.permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            else:
                t = t.float().unsqueeze(0)
            batch[k] = t.to(device)
        with torch.inference_mode():
            act = policy.select_action(batch)
        return act.squeeze(0).detach().cpu().numpy().astype(np.float32)

    return _act


def evaluate_policy(
    eval_poses_file: Path,
    *,
    policy_kind: str = "checkpoint",    # "checkpoint" | "expert_replay" | "random"
    checkpoint_dir: Path | None = None,
    condition: str = "C1",
    materials: list[str] = ("matte", "metal", "glass"),
    out_jsonl: Path = PROJECT_ROOT / "outputs" / "eval_results.jsonl",
    time_limit_factor: float = 1.5,
    max_poses_per_mesh: int | None = None,
) -> dict[str, Any]:
    eval_data = json.loads(eval_poses_file.read_text(encoding="utf-8"))
    median_steps = int(eval_data.get("median_expert_steps", 150))
    max_steps = max(40, int(round(median_steps * float(time_limit_factor))))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for m_name, m_info in eval_data["meshes"].items():
            env = PolSimEnv(
                mesh_dir=Path(m_info["mesh_dir"]),
                material="matte",
                object_scale=float(m_info.get("scale", 1.0)),
            )
            poses = m_info["poses"][:max_poses_per_mesh] if max_poses_per_mesh else m_info["poses"]
            try:
                for pose_entry in poses:
                    for mat in materials:
                        r_seed = int(pose_entry["pose_seed"]) * 10 + {"matte": 1, "metal": 2, "glass": 3}[mat]
                        if policy_kind == "expert_replay":
                            expert_acts = np.asarray(pose_entry["expert_actions"], dtype=np.float32)

                            def _fn(_obs, step_i, acts=expert_acts):
                                return acts[min(step_i, len(acts) - 1)]

                        elif policy_kind == "random":
                            rng_r = np.random.default_rng(r_seed)
                            lo, hi = env.arm_ctrl_lo, env.arm_ctrl_hi

                            def _fn(_obs, _step_i, rng=rng_r, l=lo, h=hi):
                                q = np.clip(env.arm_home + rng.uniform(-0.4, 0.4, size=7), l, h)
                                return np.concatenate([q, [float(rng.random() > 0.5)]]).astype(np.float32)

                        else:
                            if checkpoint_dir is None:
                                raise ValueError("--checkpoint diperlukan saat policy_kind=checkpoint")
                            _fn = make_lerobot_policy_fn(checkpoint_dir, condition, r_seed)

                        rec = run_single_rollout(
                            env,
                            _fn,
                            pose_entry=pose_entry,
                            material=mat,
                            condition=condition,
                            max_steps=max_steps,
                            rollout_seed=r_seed,
                        )
                        rec["mesh"] = m_name
                        rec["policy_kind"] = policy_kind
                        records.append(rec)
                        fh.write(json.dumps(rec) + "\n")
            finally:
                env.close()

    elapsed = time.perf_counter() - t0
    by_mat = {}
    for mat in materials:
        sub = [r for r in records if r["material"] == mat]
        by_mat[mat] = {
            "n": len(sub),
            "success_rate": float(np.mean([r["success"] for r in sub])) if sub else 0.0,
            "grasp_attempt_rate": float(np.mean([r["grasp_attempt"] for r in sub])) if sub else 0.0,
        }
    summary = {
        "policy_kind": policy_kind,
        "condition": condition,
        "total_rollouts": len(records),
        "seconds_per_rollout": elapsed / max(len(records), 1),
        "by_material": by_mat,
        "out_jsonl": str(out_jsonl),
    }
    out_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Closed-loop evaluation harness (Training Plan T2).")
    ap.add_argument("--generate-eval-poses", action="store_true", help="Bangkitkan data/labels/eval_poses.json")
    ap.add_argument("--poses-per-mesh", type=int, default=50)
    ap.add_argument("--meshes", nargs="+", default=None)
    ap.add_argument("--allow-non-watertight", action="store_true")
    ap.add_argument("--eval-poses-file", type=Path, default=PROJECT_ROOT / "data" / "labels" / "eval_poses.json")
    ap.add_argument("--policy-kind", choices=["checkpoint", "expert_replay", "random"], default="checkpoint")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--condition", choices=list(CONDITION_SPECS), default="C1")
    ap.add_argument("--out-jsonl", type=Path, default=PROJECT_ROOT / "outputs" / "eval_results.jsonl")
    ap.add_argument("--max-poses-per-mesh", type=int, default=None)
    args = ap.parse_args(argv)

    if args.generate_eval_poses:
        generate_fixed_eval_poses(
            poses_per_mesh=args.poses_per_mesh,
            out_file=args.eval_poses_file,
            mesh_override=args.meshes,
            require_watertight=not bool(args.allow_non_watertight),
        )
        return 0

    evaluate_policy(
        args.eval_poses_file,
        policy_kind=args.policy_kind,
        checkpoint_dir=args.checkpoint,
        condition=args.condition,
        out_jsonl=args.out_jsonl,
        max_poses_per_mesh=args.max_poses_per_mesh,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
