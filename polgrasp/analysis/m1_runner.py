"""Plan D M1 runner: offline action-shift analysis and resumable closed-loop intervention rollouts.

Supports both ACT (`polgrasp.eval._load_planb_act_bundle`) and SmolVLA
(`polgrasp.vla_eval.load_smolvla_bundle`) with identical `PolSimEnv`, `eval_poses.json`,
success criteria, and atomic per-rollout JSONL appending under `results/xai/<analysis_id>.jsonl`.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from polgrasp.analysis.interventions import (
    apply_intervention,
    build_fixed_shuffle_map,
    resolve_polar_key,
)
from polgrasp.eval import (
    _load_planb_act_bundle,
    _make_planb_policy_fn,
    append_rollout_record,
    load_completed_rollout_keys,
)
from train.eval_policy import _build_policy_obs_dict, run_single_rollout
from polgrasp.vla_data import VLA_INSTRUCTION_DEFAULT
from polgrasp.vla_eval import (
    _to_smolvla_batch,
    build_vla_obs_from_pol_env,
    load_smolvla_bundle,
)

MATERIALS = ("matte", "metal", "glass")
MAT_SEED_OFFSET = {"matte": 1, "metal": 2, "glass": 3}


def extract_stats_from_preprocessor(checkpoint_dir: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Read training-split mean & std for `key` from checkpoint's `policy_preprocessor.json` or `meta/stats.json`.

    Falls back to reading the safetensors/json normalization stats stored inside `pretrained_model/`.
    """
    pm = Path(checkpoint_dir)
    if (pm / "pretrained_model").is_dir():
        pm = pm / "pretrained_model"
    # Check policy_preprocessor.json / *.safetensors stats via LeRobot preprocessor or json
    for cand in (pm / "policy_preprocessor.json", pm / "stats.json"):
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            # Direct stats.json format
            if key in raw and isinstance(raw[key], dict) and "mean" in raw[key]:
                return (
                    np.asarray(raw[key]["mean"], dtype=np.float32).reshape(-1),
                    np.asarray(raw[key]["std"], dtype=np.float32).reshape(-1),
                )
            # LeRobot pipeline json format
            for step in raw.get("steps") or []:
                cfg = step.get("config") or {}
                stats = cfg.get("stats") or {}
                if key in stats and isinstance(stats[key], dict):
                    return (
                        np.asarray(stats[key]["mean"], dtype=np.float32).reshape(-1),
                        np.asarray(stats[key]["std"], dtype=np.float32).reshape(-1),
                    )
    # Fallback: load safetensors state dict of normalizer if present
    st_files = sorted(pm.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    if st_files:
        from safetensors.torch import load_file

        sd = load_file(str(st_files[0]))
        m_k = f"{key}.mean"
        s_k = f"{key}.std"
        if m_k in sd and s_k in sd:
            return (
                sd[m_k].float().cpu().numpy().reshape(-1),
                sd[s_k].float().cpu().numpy().reshape(-1),
            )
    raise KeyError(f"Could not find normalization mean/std for {key!r} under {pm}")


def extract_action_std(checkpoint_dir: Path) -> np.ndarray:
    """Read 8-D training-split action std for normalized offline action-shift scaling."""
    pm = Path(checkpoint_dir)
    if (pm / "pretrained_model").is_dir():
        pm = pm / "pretrained_model"
    for pat in (
        "policy_postprocessor_step_*_unnormalizer_processor.safetensors",
        "policy_preprocessor_step_*_normalizer_processor.safetensors",
    ):
        files = sorted(pm.glob(pat))
        if files:
            from safetensors.torch import load_file

            sd = load_file(str(files[0]))
            if "action.std" in sd:
                return np.maximum(sd["action.std"].float().cpu().numpy().reshape(-1)[:8], 1e-6)
    _, std = extract_stats_from_preprocessor(checkpoint_dir, "action")
    return np.maximum(std[:8], 1e-6)


def _predict_chunk_act(bundle: tuple[Any, Any, Any, Any], pol_obs: dict[str, Any], seed: int) -> np.ndarray:
    """Predict full action chunk (T, 8) for ACT given a single pre-norm observation dict."""
    import torch

    policy, preprocessor, postprocessor, _device = bundle
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    policy.reset()
    batch: dict[str, Any] = {}
    for k, v in pol_obs.items():
        t = torch.from_numpy(np.asarray(v))
        if k.startswith("observation.images."):
            if t.dtype == torch.uint8:
                t = t.permute(2, 0, 1).float().div(255.0)
            else:
                t = t.permute(2, 0, 1).float()
        else:
            t = t.float()
        batch[k] = t
    pre_batch = preprocessor(batch)
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(pre_batch)
    # chunk shape (1, T, D) -> unnormalize each step
    chunk_s = chunk.squeeze(0)
    unnorm = postprocessor(chunk_s)
    arr = unnorm.detach().cpu().numpy().astype(np.float32)
    n_exec = int(getattr(policy.config, "n_action_steps", arr.shape[0]))
    return arr[:n_exec, :8]


def _predict_chunk_smolvla(bundle: tuple[Any, Any, Any, Any], vla_obs: dict[str, Any], seed: int) -> np.ndarray:
    """Predict full action chunk (T, 8) for SmolVLA given a single pre-norm observation dict."""
    import torch

    policy, preprocessor, postprocessor, device = bundle
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    policy.reset()
    batch = _to_smolvla_batch(vla_obs, device)
    batch = preprocessor(batch)
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(batch)
    chunk_s = chunk.squeeze(0)
    unnorm = postprocessor(chunk_s)
    arr = unnorm.detach().cpu().numpy().astype(np.float32)
    n_exec = int(getattr(policy.config, "n_action_steps", arr.shape[0]))
    return arr[:n_exec, :8]


def normalized_action_shift(chunk_a: np.ndarray, chunk_b: np.ndarray, action_std: np.ndarray) -> float:
    """Mean per-step L2 action shift divided by training-split action std per dimension."""
    diff = (np.asarray(chunk_a, dtype=np.float64) - np.asarray(chunk_b, dtype=np.float64)) / action_std.reshape(1, -1)
    return float(np.mean(np.linalg.norm(diff, axis=-1)))


def run_m1_offline(
    *,
    run_id: str,
    policy_family: str,
    condition: str,
    checkpoint_dir: Path,
    eval_poses_file: Path,
    repo_root: Path,
    analysis_cfg: dict[str, Any],
    out_jsonl: Path,
    max_poses_per_mesh: int = 25,
) -> dict[str, Any]:
    """Run M1 offline action-shift probe across I0 noise floor, I1..I6, and context ablations."""
    from pol_env import PolSimEnv

    fam = str(policy_family).lower()
    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    m1_cfg = analysis_cfg["m1_interventions"]
    shuf_seed = int(m1_cfg.get("shuffle_mapping_seed", 20261215))
    blur_sigma = float(m1_cfg.get("i3_gaussian_blur_sigma_px", 5.0))
    noise_std = float(m1_cfg.get("i4_additive_noise_std_norm", 0.5))
    seed_off = int(analysis_cfg["evaluation"].get("rollout_seed_offset_i0_repeat", 7777))

    bundle = _load_planb_act_bundle(checkpoint_dir) if fam == "act" else load_smolvla_bundle(checkpoint_dir)
    action_std = extract_action_std(checkpoint_dir)
    pol_key = resolve_polar_key(fam)
    has_pol = (fam == "act" and condition in ("C3", "C4", "C5")) or (fam == "smolvla" and condition in ("V3a", "V3b", "V5"))
    pol_mean, pol_std = extract_stats_from_preprocessor(checkpoint_dir, pol_key) if has_pol else (None, None)
    ctx_keys = list((m1_cfg.get("context_ablation_streams") or {}).get(run_id, []))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for m_name, m_info in eval_data["meshes"].items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        poses = list(m_info["poses"])[: int(max_poses_per_mesh)]
        shuf_map = build_fixed_shuffle_map(len(poses), seed=shuf_seed)

        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=float(m_info.get("scale", 1.0)))
        try:
            # Pre-render initial obs for all (pose_idx, mat) once (fast, exact donor lookup for I1, I6, context)
            obs_cache: dict[tuple[int, str], dict[str, Any]] = {}
            obs_cache_rep: dict[tuple[int, str], dict[str, Any]] = {}
            for p_i, p_e in enumerate(poses):
                p_seed = int(p_e.get("pose_seed", p_i))
                p_arr = np.asarray(p_e["object_pose"], dtype=np.float64)
                for mat in MATERIALS:
                    env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                    r_seed = p_seed * 10 + MAT_SEED_OFFSET[mat]
                    raw_obs = env.get_pol_observation(sensor_seed=r_seed * 10000, include_polar=True, step_idx=0)
                    raw_rep = env.get_pol_observation(sensor_seed=(r_seed + seed_off) * 10000, include_polar=True, step_idx=0)
                    if fam == "act":
                        obs_cache[(p_i, mat)] = _build_policy_obs_dict(raw_obs, condition)
                        obs_cache_rep[(p_i, mat)] = _build_policy_obs_dict(raw_rep, condition)
                    else:
                        v_cond = "V3a" if condition == "V5" else condition
                        obs_cache[(p_i, mat)] = build_vla_obs_from_pol_env(raw_obs, v_cond, instruction=VLA_INSTRUCTION_DEFAULT)
                        obs_cache_rep[(p_i, mat)] = build_vla_obs_from_pol_env(raw_rep, v_cond, instruction=VLA_INSTRUCTION_DEFAULT)

            pred_fn = _predict_chunk_act if fam == "act" else _predict_chunk_smolvla
            for p_i, p_e in enumerate(poses):
                p_seed = int(p_e.get("pose_seed", p_i))
                d_idx = shuf_map[p_i]
                for mat in MATERIALS:
                    r_seed = p_seed * 10 + MAT_SEED_OFFSET[mat]
                    base_obs = obs_cache[(p_i, mat)]
                    chunk_i0 = pred_fn(bundle, base_obs, r_seed)
                    # I0 noise floor (different sensor seed, same pose & material)
                    chunk_rep = pred_fn(bundle, obs_cache_rep[(p_i, mat)], r_seed + seed_off)
                    shifts: dict[str, float] = {
                        "I0_noise_floor": normalized_action_shift(chunk_i0, chunk_rep, action_std),
                    }
                    if has_pol:
                        # I1 shuffle
                        obs_i1 = apply_intervention(base_obs, intervention="I1_shuffle", policy_family=fam, donor_img=obs_cache[(d_idx, mat)][pol_key])
                        shifts["I1_shuffle"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_i1, r_seed), action_std)
                        # I2 neutral
                        obs_i2 = apply_intervention(base_obs, intervention="I2_neutral", policy_family=fam, train_mean=pol_mean)
                        shifts["I2_neutral"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_i2, r_seed), action_std)
                        # I3 blur
                        obs_i3 = apply_intervention(base_obs, intervention="I3_blur", policy_family=fam, blur_sigma_px=blur_sigma)
                        shifts["I3_blur"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_i3, r_seed), action_std)
                        # I4 noise
                        obs_i4 = apply_intervention(base_obs, intervention="I4_noise", policy_family=fam, train_std=pol_std, noise_std_norm=noise_std, rng=np.random.default_rng(r_seed + 404))
                        shifts["I4_noise"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_i4, r_seed), action_std)
                        # I5 channel split (raw-channel pol only: C3, C4, C5, V3a, V5)
                        if condition != "V3b":
                            obs_d = apply_intervention(base_obs, intervention="I5_dolp_only", policy_family=fam, train_mean=pol_mean)
                            obs_a = apply_intervention(base_obs, intervention="I5_aolp_only", policy_family=fam, train_mean=pol_mean)
                            shifts["I5_dolp_only"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_d, r_seed), action_std)
                            shifts["I5_aolp_only"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_a, r_seed), action_std)
                        # I6 cross-material swap (same pose, polarization of another material; glass<->matte, metal->glass)
                        other_mat = "matte" if mat == "glass" else "glass"
                        obs_i6 = apply_intervention(base_obs, intervention="I6_cross_material", policy_family=fam, donor_img=obs_cache[(p_i, other_mat)][pol_key])
                        shifts["I6_cross_material"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_i6, r_seed), action_std)

                    # Context stream ablations
                    for ck in ctx_keys:
                        if ck in base_obs:
                            obs_ctx = apply_intervention(base_obs, intervention="context_shuffle", policy_family=fam, target_key=ck, donor_img=obs_cache[(d_idx, mat)][ck])
                            short_k = ck.split(".")[-1]
                            shifts[f"ctx_{short_k}"] = normalized_action_shift(chunk_i0, pred_fn(bundle, obs_ctx, r_seed), action_std)

                    rec = {
                        "run_id": run_id,
                        "policy_family": fam,
                        "condition": condition,
                        "mesh": m_name,
                        "pose_id": p_seed,
                        "material": mat,
                        "shifts": {k: round(v, 5) for k, v in shifts.items()},
                    }
                    records.append(rec)
        finally:
            env.close()

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    # Aggregate mean shifts per material
    summary: dict[str, Any] = {"run_id": run_id, "n_frames": len(records), "by_material": {}}
    all_keys = sorted({k for r in records for k in r["shifts"].keys()})
    for mat in MATERIALS:
        sub = [r for r in records if r["material"] == mat]
        summary["by_material"][mat] = {
            k: round(float(np.mean([r["shifts"][k] for r in sub if k in r["shifts"]])), 5)
            for k in all_keys
        }
    return summary


def run_m1_closed_loop_cell(
    *,
    analysis_id: str,
    run_id: str,
    policy_family: str,
    condition: str,
    checkpoint_dir: Path,
    intervention: str,
    level: str,
    eval_poses_file: Path,
    results_dir: Path,
    repo_root: Path,
    analysis_cfg: dict[str, Any],
    max_poses_per_mesh: int = 25,
    target_key: str | None = None,
    rollout_seed_offset: int = 0,
    loaded_bundle: tuple[Any, Any, Any, Any] | None = None,
) -> dict[str, Any]:
    """Resumable closed-loop evaluation of one Plan D M1 cell (appends per rollout)."""
    import torch
    from pol_env import PolSimEnv

    fam = str(policy_family).lower()
    eval_data = json.loads(Path(eval_poses_file).read_text(encoding="utf-8"))
    median_steps = int(eval_data.get("median_expert_steps", 90))
    max_steps = max(40, int(round(median_steps * 1.5)))
    m1_cfg = analysis_cfg["m1_interventions"]
    shuf_seed = int(m1_cfg.get("shuffle_mapping_seed", 20261215))
    blur_sigma = float(m1_cfg.get("i3_gaussian_blur_sigma_px", 5.0))
    noise_std = float(m1_cfg.get("i4_additive_noise_std_norm", 0.5))

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = results_dir / f"{analysis_id}.jsonl"
    completed = load_completed_rollout_keys(out_jsonl)

    bundle = loaded_bundle
    if bundle is None:
        bundle = _load_planb_act_bundle(checkpoint_dir) if fam == "act" else load_smolvla_bundle(checkpoint_dir)

    key = target_key if target_key is not None else resolve_polar_key(fam)
    needs_stats = intervention in ("I2_neutral", "I4_noise", "I5_dolp_only", "I5_aolp_only")
    pol_mean, pol_std = extract_stats_from_preprocessor(checkpoint_dir, key) if needs_stats else (None, None)

    t0 = time.perf_counter()
    new_count = 0

    for m_name, m_info in eval_data["meshes"].items():
        m_dir = Path(m_info["mesh_dir"])
        if not m_dir.is_absolute():
            m_dir = (Path(repo_root) / m_dir).resolve()
        poses = list(m_info["poses"])[: int(max_poses_per_mesh)]
        shuf_map = build_fixed_shuffle_map(len(poses), seed=shuf_seed)

        env = PolSimEnv(mesh_dir=m_dir, material="matte", object_scale=float(m_info.get("scale", 1.0)))
        try:
            # Pre-render donor images for shuffle interventions (I1_shuffle, context_shuffle)
            donor_cache: dict[tuple[int, str], np.ndarray] = {}
            if intervention in ("I1_shuffle", "context_shuffle"):
                for p_i, p_e in enumerate(poses):
                    p_seed = int(p_e.get("pose_seed", p_i))
                    p_arr = np.asarray(p_e["object_pose"], dtype=np.float64)
                    for mat in MATERIALS:
                        env.reset_seed(p_seed, material=mat, object_pose=(p_arr[:3], p_arr[3:7]), settle=False)
                        raw_init = env.get_pol_observation(
                            sensor_seed=p_seed * 10000 + MAT_SEED_OFFSET[mat], include_polar=True, step_idx=0
                        )
                        if fam == "act":
                            obs_d = _build_policy_obs_dict(raw_init, condition)
                        else:
                            v_cond = "V3a" if condition == "V5" else condition
                            obs_d = build_vla_obs_from_pol_env(raw_init, v_cond, instruction=VLA_INSTRUCTION_DEFAULT)
                        donor_cache[(p_i, mat)] = np.asarray(obs_d[key]).copy()

            for p_i, p_e in enumerate(poses):
                p_seed = int(p_e.get("pose_seed", p_i))
                d_idx = shuf_map[p_i]
                for mat in MATERIALS:
                    if (m_name, p_seed, mat) in completed:
                        continue
                    r_seed = p_seed * 10 + MAT_SEED_OFFSET[mat] + int(rollout_seed_offset)
                    donor_img = donor_cache.get((d_idx, mat))
                    iv_rng = np.random.default_rng(r_seed * 31 + 17)

                    if fam == "act":
                        base_fn = _make_planb_policy_fn(checkpoint_dir, condition, r_seed, loaded_bundle=bundle)

                        def _wrapped_act(obs_d: dict[str, np.ndarray], step_i: int, _fn=base_fn, _dimg=donor_img, _rng=iv_rng) -> np.ndarray:
                            mod = apply_intervention(
                                obs_d,
                                intervention=intervention,
                                policy_family="act",
                                target_key=target_key,
                                donor_img=_dimg,
                                train_mean=pol_mean,
                                train_std=pol_std,
                                blur_sigma_px=blur_sigma,
                                noise_std_norm=noise_std,
                                rng=_rng,
                            )
                            return _fn(mod, step_i)

                        raw = run_single_rollout(
                            env,
                            _wrapped_act,
                            pose_entry=p_e,
                            material=mat,
                            condition=condition,
                            max_steps=max_steps,
                            rollout_seed=r_seed,
                        )
                    else:
                        # SmolVLA closed-loop rollout with intervention wrapper before preprocessor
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
                            vla_obs = apply_intervention(
                                vla_obs,
                                intervention=intervention,
                                policy_family="smolvla",
                                target_key=target_key,
                                donor_img=donor_img,
                                train_mean=pol_mean,
                                train_std=pol_std,
                                blur_sigma_px=blur_sigma,
                                noise_std_norm=noise_std,
                                rng=iv_rng,
                            )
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
                        ftype = "success" if succ else ("collision" if had_col else ("slip" if (ever_lift or grasp_att) else ("miss" if max_lift < 0.02 else "timeout")))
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
                        "intervention": intervention,
                        "level": str(level),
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
        m: round(sum(1 for r in recs if r["material"] == m and r["success"]) / max(sum(1 for r in recs if r["material"] == m), 1), 4)
        for m in MATERIALS
    }
    return {
        "analysis_id": analysis_id,
        "run_id": run_id,
        "intervention": intervention,
        "level": str(level),
        "n": len(recs),
        "success": n_ok,
        "rate": round(n_ok / max(len(recs), 1), 4),
        "by_material": by_mat,
        "new_rollouts": new_count,
        "seconds_per_rollout": round(elapsed / max(new_count, 1), 2) if new_count > 0 else 0.0,
    }
