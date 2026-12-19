"""Plan D M3: Test-time dose-response curves (models unchanged, trained at nominal corruption).

Sweeps:
  (a) Polarization sensor noise multiplier [0, 1, 2, 4, 8] x nominal on act_C3_s0, act_C4_s0, act_C5_s0, smolvla_V3a_s0
      - k = 0: noiseless (gain=1e9, read_sd=0.0)
      - k > 0: gain = nominal_gain / (k^2), read_sd = nominal_read_sd * k
  (b) Depth object-region dropout severity [0.0, 0.25, 0.50, 0.75, 1.0] on act_C2_s0, act_C4_s0
      - Uses dataclasses.replace(env.depth_cfg, ...) at runtime without modifying depth_corruption.py.

Note: Models were trained at nominal corruption, so M3 measures test-time robustness,
not what training at each corruption level would achieve.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from depth_corruption import DepthCorruptionConfig
from polgrasp.eval import (
    _load_planb_act_bundle,
    _make_planb_policy_fn,
    append_rollout_record,
    load_completed_rollout_keys,
)
from polgrasp.vla_data import VLA_INSTRUCTION_DEFAULT
from polgrasp.vla_eval import _to_smolvla_batch, build_vla_obs_from_pol_env, load_smolvla_bundle
from train.eval_policy import run_single_rollout

MATERIALS = ("matte", "metal", "glass")
MAT_SEED_OFFSET = {"matte": 1, "metal": 2, "glass": 3}


def make_scaled_dofp_params(nominal: dict[str, float], multiplier: float) -> dict[str, float]:
    """Scale DoFP shot & read noise std by `multiplier` (0.0 -> noiseless)."""
    m = float(multiplier)
    loss = float(nominal.get("loss", 0.4))
    gain = float(nominal.get("gain", 2000.0))
    read_sd = float(nominal.get("read_sd", 3.0))
    if m <= 0.0:
        return {"loss": loss, "gain": 1e9, "read_sd": 0.0}
    return {
        "loss": loss,
        "gain": max(1.0, gain / (m * m)),
        "read_sd": read_sd * m,
    }


def make_depth_dropout_cfg(nominal: DepthCorruptionConfig, severity: float) -> DepthCorruptionConfig:
    """Build a test-time DepthCorruptionConfig with object-region dropout fraction = `severity` in [0, 1]."""
    s = float(np.clip(severity, 0.0, 1.0))
    return dataclasses.replace(
        nominal,
        glass_type1_bg_replace_prob=0.0,
        glass_type2_invalid_zero_prob=s,
        metal_specular_dropout_prob=s,
        metal_specular_cos_threshold=-1.0,  # apply across entire metal object region uniformly
        matte_extra_dropout_prob=s,
        edge_dropout_prob=0.35 * s,
    )


def run_m3_dose_response_cell(
    *,
    analysis_id: str,
    run_id: str,
    policy_family: str,
    condition: str,
    checkpoint_dir: Path,
    sweep_type: str,  # "pol_noise" | "depth_dropout"
    level_value: float,
    eval_poses_file: Path,
    results_dir: Path,
    repo_root: Path,
    max_poses_per_mesh: int = 25,
    loaded_bundle: tuple[Any, Any, Any, Any] | None = None,
) -> dict[str, Any]:
    """Resumable closed-loop evaluation of one M3 dose-response cell (appends per rollout)."""
    import torch
    from pol_env import PolSimEnv

    fam = str(policy_family).lower()
    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    median_steps = int(eval_data.get("median_expert_steps", 90))
    max_steps = max(40, int(round(median_steps * 1.5)))

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = results_dir / f"{analysis_id}.jsonl"
    completed = load_completed_rollout_keys(out_jsonl)

    bundle = loaded_bundle
    if bundle is None:
        bundle = _load_planb_act_bundle(checkpoint_dir) if fam == "act" else load_smolvla_bundle(checkpoint_dir)

    t0 = time.perf_counter()
    new_count = 0

    for m_name, m_info in eval_data["meshes"].items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        poses = list(m_info["poses"])[: int(max_poses_per_mesh)]

        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=float(m_info.get("scale", 1.0)))
        try:
            if sweep_type == "pol_noise":
                env.dofp_params = make_scaled_dofp_params(env.dofp_params, level_value)
            elif sweep_type == "depth_dropout":
                env.depth_cfg = make_depth_dropout_cfg(env.depth_cfg, level_value)
            else:
                raise ValueError(f"Unknown sweep_type: {sweep_type!r}")

            for p_i, p_e in enumerate(poses):
                p_seed = int(p_e.get("pose_seed", p_i))
                for mat in MATERIALS:
                    if (m_name, p_seed, mat) in completed:
                        continue
                    r_seed = p_seed * 10 + MAT_SEED_OFFSET[mat]

                    if fam == "act":
                        base_fn = _make_planb_policy_fn(checkpoint_dir, condition, r_seed, loaded_bundle=bundle)
                        raw = run_single_rollout(
                            env,
                            base_fn,
                            pose_entry=p_e,
                            material=mat,
                            condition=condition,
                            max_steps=max_steps,
                            rollout_seed=r_seed,
                        )
                    else:
                        policy, preprocessor, postprocessor, device = bundle
                        torch.manual_seed(int(r_seed))
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(int(r_seed))
                        policy.reset()
                        p_arr = np.asarray(p_e["object_pose"], dtype=np.float64)
                        env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                        init_z = float(env.get_object_pose()[0][2])
                        hold_req = max(1, int(round(1.0 * env.pol_fps)))
                        consec_hold = 0
                        t_succ: int | None = None
                        grasp_att = False
                        ever_lift = False
                        had_col = False
                        max_lift = 0.0
                        v_cond = "V3a" if condition == "V5" else condition

                        for step_i in range(max_steps):
                            obs = env.get_pol_observation(
                                sensor_seed=r_seed * 10000 + step_i,
                                include_polar=(v_cond in ("V3a", "V3b")),
                                step_idx=step_i,
                            )
                            vla_obs = build_vla_obs_from_pol_env(obs, v_cond, instruction=VLA_INSTRUCTION_DEFAULT)
                            batch = preprocessor(_to_smolvla_batch(vla_obs, device))
                            with torch.inference_mode():
                                act_t = policy.select_action(batch)
                            act_t = postprocessor(act_t)
                            act = act_t.squeeze(0).detach().cpu().numpy().astype(np.float32).reshape(-1)[:8]
                            env.step_control(act)
                            obj_z = float(env.get_object_pose()[0][2])
                            lift_m = obj_z - init_z
                            max_lift = max(max_lift, lift_m)
                            contacts = env.get_object_contacts()
                            if contacts["both_fingers"] and float(act[7]) > 0.5:
                                grasp_att = True
                            if lift_m >= 0.04 and contacts["both_fingers"]:
                                ever_lift = True
                            if env.check_arm_table_collision():
                                had_col = True
                            if lift_m >= 0.10 and contacts["both_fingers"]:
                                consec_hold += 1
                                if consec_hold >= hold_req and t_succ is None:
                                    t_succ = step_i - hold_req + 1
                                    break
                            else:
                                consec_hold = 0
                        succ = t_succ is not None
                        ftype = (
                            "success"
                            if succ
                            else (
                                "collision"
                                if had_col
                                else ("slip" if (ever_lift or grasp_att) else ("miss" if max_lift < 0.02 else "timeout"))
                            )
                        )
                        raw = {
                            "success": bool(succ),
                            "grasp_attempt": bool(grasp_att),
                            "time_to_success_steps": t_succ,
                            "failure_type": ftype,
                            "max_lift_m": float(max_lift),
                        }

                    rec = {
                        "run_id": run_id,
                        "analysis_id": analysis_id,
                        "intervention": sweep_type,
                        "level": str(level_value),
                        "pose_id": p_seed,
                        "mesh": m_name,
                        "material": mat,
                        "success": bool(raw["success"]),
                        "grasp_attempt": bool(raw["grasp_attempt"]),
                        "steps_to_success": raw["time_to_success_steps"],
                        "failure_type": str(raw["failure_type"]),
                        "rollout_seed": int(r_seed),
                    }
                    append_rollout_record(out_jsonl, rec)
                    completed.add((m_name, p_seed, mat))
                    new_count += 1
        finally:
            env.close()

    elapsed = time.perf_counter() - t0
    recs = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_ok = sum(1 for r in recs if r["success"])
    by_mat = {
        m: round(
            sum(1 for r in recs if r["material"] == m and r["success"]) / max(sum(1 for r in recs if r["material"] == m), 1),
            4,
        )
        for m in MATERIALS
    }
    return {
        "analysis_id": analysis_id,
        "run_id": run_id,
        "sweep_type": sweep_type,
        "level": float(level_value),
        "n": len(recs),
        "success": n_ok,
        "rate": round(n_ok / max(len(recs), 1), 4),
        "by_material": by_mat,
        "new_rollouts": new_count,
        "seconds_per_rollout": round(elapsed / max(new_count, 1), 2) if new_count > 0 else 0.0,
    }
