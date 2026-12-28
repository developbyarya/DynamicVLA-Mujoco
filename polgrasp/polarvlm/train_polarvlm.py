"""Plan F training loop: F2 (shared 4th cam) & F3/F4 (PolarVLM separate SigLIP Stage 1 -> Stage 2 LoRA).

Reuses strictly train-split `prod_v2` episodes (`480` eps via `splits.json`), train-only state/action stats,
per-mesh pose-seed derangement (`seed=20261222`) for F4, neutral `camera2` polar-RGB dropout (`p_drop=0.30`),
and non-invasive A100 SDPA + compiled frozen RGB SigLIP accelerations.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from polgrasp.adapter.label_bank import build_pose_seed_shuffle_map
from polgrasp.adapter.model import make_siglip_neutral_rgb
from polgrasp.adapter.train_stage_b import _compute_train_only_vector_stats, _cosine_warmup_lr
from polgrasp.polarvlm import POLAR_BRANCH_KEY
from polgrasp.polarvlm.model import PolarVLMConfig, SmolVLAPolarVLMPolicy
from polgrasp.vla_data import VLA_INSTRUCTION_DEFAULT


class PolarVLMDataset(Dataset):
    """Thin read-only view over train-split `LeRobotDataset` supplying RGB cameras + `observation.images.polar_pol_branch`."""

    def __init__(
        self,
        base_ds: Any,
        *,
        episodes_jsonl: Path,
        shuffle_pol: bool = False,
        mapping_seed: int = 20261222,
    ) -> None:
        self.base_ds = base_ds
        self.shuffle_pol = bool(shuffle_pol)
        ep_recs = [json.loads(ln) for ln in Path(episodes_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.ep_to_meta = {int(r["episode_id"]): r for r in ep_recs}

        self.ep_frame_to_ds_idx: dict[tuple[int, int], int] = {}
        self.seed_mat_to_ep: dict[tuple[str, str, int], int] = {}
        self.ep_len: dict[int, int] = {}

        hf_ds = base_ds.hf_dataset
        ep_col = hf_ds["episode_index"]
        fr_col = hf_ds["frame_index"]
        seen_eps: set[int] = set()
        for ds_i in range(len(base_ds)):
            e = int(ep_col[ds_i])
            f = int(fr_col[ds_i])
            self.ep_frame_to_ds_idx[(e, f)] = ds_i
            seen_eps.add(e)
            if f + 1 > self.ep_len.get(e, 0):
                self.ep_len[e] = f + 1

        seeds_by_mesh: dict[str, set[int]] = {}
        for e in seen_eps:
            rec = self.ep_to_meta[e]
            m = str(rec["mesh"])
            self.seed_mat_to_ep[(m, str(rec["material"]), int(rec["seed"]))] = e
            seeds_by_mesh.setdefault(m, set()).add(int(rec["seed"]))

        self.per_mesh_shuffle_map: dict[str, dict[int, int]] = {
            m: build_pose_seed_shuffle_map(sorted(s_set), seed=int(mapping_seed))
            for m, s_set in seeds_by_mesh.items()
        }

    def __len__(self) -> int:
        return len(self.base_ds)

    def _get_donor_polar_pol(self, ep_id: int, frame_idx: int) -> torch.Tensor:
        rec = self.ep_to_meta[ep_id]
        mesh = str(rec["mesh"])
        p_seed = int(rec["seed"])
        d_seed = int(self.per_mesh_shuffle_map[mesh][p_seed])
        assert d_seed != p_seed, f"F4 shuffle map leaked identical pose seed {p_seed}"
        d_ep = self.seed_mat_to_ep[(mesh, str(rec["material"]), d_seed)]
        d_fr = min(frame_idx, self.ep_len[d_ep] - 1)
        return self.base_ds[self.ep_frame_to_ds_idx[(d_ep, d_fr)]]["observation.images.polar_pol"]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base_ds[idx])
        ep_id = int(item["episode_index"])
        fr_id = int(item["frame_index"])
        pol_t = self._get_donor_polar_pol(ep_id, fr_id) if self.shuffle_pol else item["observation.images.polar_pol"]

        out: dict[str, Any] = {
            "observation.state": item["observation.state"],
            "observation.images.camera1": item["observation.images.wrist_rgb"],
            "observation.images.camera2": item["observation.images.polar_rgb"],
            "observation.images.camera3": item["observation.images.global_rgb"],
            POLAR_BRANCH_KEY: pol_t,
            "action": item["action"],
            "task": VLA_INSTRUCTION_DEFAULT,
        }
        if "action_is_pad" in item:
            out["action_is_pad"] = item["action_is_pad"]
        return out


def apply_polar_rgb_dropout_(
    batch: dict[str, Any],
    *,
    p_drop: float,
    generator: torch.Generator | None = None,
) -> int:
    """Replace ONLY `camera2` (`polar_rgb`) with neutral `0.5` (`0.0` after `img*2-1`) with probability `p_drop`."""
    if p_drop <= 0.0:
        return 0
    cam2 = batch["observation.images.camera2"]
    bs = int(cam2.shape[0])
    mask = torch.rand(bs, generator=generator, device="cpu").to(cam2.device) < float(p_drop)
    n_drop = int(mask.sum().item())
    if n_drop == 0:
        return 0
    cam2 = cam2.clone()
    cam2[mask] = make_siglip_neutral_rgb(cam2[mask])
    batch["observation.images.camera2"] = cam2
    return n_drop


def _build_optimizer(policy: SmolVLAPolarVLMPolicy, tr_cfg: dict[str, Any], branch_lr: float) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter]]:
    exp_params = [p for p in policy.base_policy.parameters() if p.requires_grad]
    br_params = [p for p in policy.polar_branch.parameters() if p.requires_grad] if policy.polar_branch is not None else []
    groups: list[dict[str, Any]] = [{"params": exp_params, "lr": float(tr_cfg["expert_lr"])}]
    if br_params:
        groups.append({"params": br_params, "lr": float(branch_lr)})
    kw: dict[str, Any] = dict(
        betas=tuple(float(x) for x in tr_cfg["optimizer_betas"]),
        eps=float(tr_cfg["optimizer_eps"]),
        weight_decay=float(tr_cfg["optimizer_weight_decay"]),
    )
    if torch.cuda.is_available():
        kw["fused"] = True
    return torch.optim.AdamW(groups, **kw), exp_params + br_params


def train_polarvlm(
    *,
    condition: str,
    lerobot_train_root: Path,
    episodes_jsonl: Path,
    polarvlm_cfg_yaml: dict[str, Any],
    output_dir: Path,
    stage1_steps_override: int | None = None,
    stage2_steps_override: int | None = None,
    seed: int = 0,
    num_workers: int = 12,
    resume: bool = True,
    use_sdpa: bool = True,
    compile_frozen_vision: bool = True,
) -> dict[str, Any]:
    """Train a Plan F condition (F2 shared 4th cam, or F3/F4 two-stage PolarVLM branch)."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = output_dir / "train_metrics.jsonl"

    cond_cfg = polarvlm_cfg_yaml["conditions"][condition]
    tr_cfg = polarvlm_cfg_yaml["training"]
    bp_cfg = polarvlm_cfg_yaml["base_policy"]
    pb_cfg = polarvlm_cfg_yaml["polar_branch"]

    s1_steps = int(stage1_steps_override if stage1_steps_override is not None else cond_cfg["stage1_steps"])
    s2_steps = int(stage2_steps_override if stage2_steps_override is not None else cond_cfg["stage2_steps"])
    total_steps = s1_steps + s2_steps
    batch_size = int(tr_cfg["batch_size"])
    save_freq = int(tr_cfg["save_freq"])
    p_drop = float(tr_cfg["p_drop_polar_rgb"])

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Strictly filter train-split episodes via splits.json (480 eps, zero val/test leakage!)
    ep_recs_all = [json.loads(ln) for ln in Path(episodes_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    splits_obj = json.loads((Path(episodes_jsonl).parent / "splits.json").read_text(encoding="utf-8"))
    train_seeds = {int(s) for s in splits_obj["all_seeds"]["train"]}
    non_train_seeds = {int(s) for sp in ("val", "test") for s in splits_obj["all_seeds"][sp]}
    train_ep_ids = sorted(int(r["episode_id"]) for r in ep_recs_all if int(r["seed"]) in train_seeds)
    non_train_ids = {int(r["episode_id"]) for r in ep_recs_all if int(r["seed"]) in non_train_seeds}
    assert len(train_ep_ids) > 0 and not (set(train_ep_ids) & non_train_ids)

    ds_meta = LeRobotDatasetMetadata(repo_id="local/polarimetric_grasp", root=lerobot_train_root)
    fps = float(ds_meta.fps)
    base_ds = LeRobotDataset(
        repo_id="local/polarimetric_grasp",
        root=lerobot_train_root,
        episodes=train_ep_ids,
        delta_timestamps={"action": [i / fps for i in range(int(bp_cfg["chunk_size"]))]},
    )
    ds = PolarVLMDataset(
        base_ds,
        episodes_jsonl=episodes_jsonl,
        shuffle_pol=bool(cond_cfg.get("shuffle_pol", False)),
        mapping_seed=int(polarvlm_cfg_yaml["shuffle_control"]["mapping_seed"]),
    )

    # 2. Load frozen-VLM SmolVLAPolicy + train-only stats pre/postprocessors
    base_policy = SmolVLAPolicy.from_pretrained(str(bp_cfg["policy_path"]))
    base_policy.config.freeze_vision_encoder = True
    base_policy.config.train_expert_only = True
    base_policy.config.train_state_proj = True
    base_policy.config.chunk_size = int(bp_cfg["chunk_size"])
    base_policy.config.n_action_steps = int(bp_cfg["n_action_steps"])
    base_policy.config.device = str(device)
    base_policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    base_policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(8,))
    for ck in ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"):
        base_policy.config.input_features[ck] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320))

    raw_stats = dict(base_ds.meta.stats)
    v1_stats = {
        "observation.state": _compute_train_only_vector_stats(base_ds.hf_dataset, "observation.state"),
        "action": _compute_train_only_vector_stats(base_ds.hf_dataset, "action"),
        "observation.images.camera1": raw_stats["observation.images.wrist_rgb"],
        "observation.images.camera2": raw_stats["observation.images.polar_rgb"],
        "observation.images.camera3": raw_stats["observation.images.global_rgb"],
    }
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=base_policy.config, dataset_stats=v1_stats)

    # 3. Attach PolarVLM branch (or shared 4th cam for F2)
    p_cfg = PolarVLMConfig(
        mode=str(cond_cfg["mode"]),
        condition=str(condition),
        image_size=tuple(int(x) for x in pb_cfg["image_size"]),
        vlm_hidden_size=int(base_policy.model.vlm_with_expert.config.text_config.hidden_size),
        lora_r=int(pb_cfg["lora"]["r"]),
        lora_alpha=float(pb_cfg["lora"]["alpha"]),
        lora_dropout=float(pb_cfg["lora"]["dropout"]),
        lora_targets=tuple(str(x) for x in pb_cfg["lora"]["target_modules"]),
        stage=1,
        gradient_checkpointing=bool(pb_cfg.get("gradient_checkpointing", False)),
    )
    policy = SmolVLAPolarVLMPolicy(base_policy, p_cfg).to(device)

    dl_kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 4
    loader = DataLoader(ds, **dl_kwargs)
    data_iter = iter(loader)

    # Calibrate initial polar branch scale to match frozen RGB SigLIP token RMS norm
    calibrated_scale = 0.0
    if policy.polar_branch is not None:
        first_raw = next(data_iter)
        calibrated_scale = policy.calibrate_scale(first_raw["observation.images.camera2"].to(device))
        print(f"[planf:{condition}] Calibrated polar_branch.scale = {calibrated_scale:.4f}", flush=True)

    # Resume support
    start_step = 0
    active_stage = 1
    opt, train_params = _build_optimizer(policy, tr_cfg, float(tr_cfg["branch_lr_stage1"]))
    if resume:
        existing = sorted([p for p in ckpt_root.glob("step_*") if (p / "train_state.pt").is_file()])
        if existing:
            last_c = existing[-1]
            st_obj = torch.load(last_c / "train_state.pt", map_location="cpu", weights_only=False)
            active_stage = int(st_obj.get("stage", 1))
            if active_stage == 2 and policy.polar_branch is not None:
                policy.set_stage(2)
                opt, train_params = _build_optimizer(policy, tr_cfg, float(tr_cfg["branch_lr_stage2"]))
            policy.base_policy.load_state_dict(st_obj["base_policy_state_dict"])
            if policy.polar_branch is not None and "polar_branch_state_dict" in st_obj:
                policy.polar_branch.load_state_dict(st_obj["polar_branch_state_dict"])
            opt.load_state_dict(st_obj["optimizer_state_dict"])
            start_step = int(st_obj["step"])
            print(f"[planf:{condition}] Resumed at step {start_step}/{total_steps} (stage {active_stage})", flush=True)

    # Non-invasive CUDA accelerations (never edits lerobot; cleanly unwrapped before saves)
    vwe = policy.base_policy.model.vlm_with_expert
    orig_get_iface = vwe.get_attention_interface
    orig_vision_model = vwe.get_vlm_model().vision_model
    compiled_vision_model = None
    if torch.cuda.is_available() and use_sdpa:
        import torch.nn.functional as _F

        def _sdpa_attn(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
            q = query_states.transpose(1, 2)
            k = key_states.transpose(1, 2)
            v = value_states.transpose(1, 2)
            n_rep = q.shape[1] // k.shape[1]
            if n_rep > 1:
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
            dt = q.dtype
            out = _F.scaled_dot_product_attention(
                q, k.to(dt), v.to(dt), attn_mask=attention_mask[:, None, :, :], scale=head_dim**-0.5
            )
            return out.transpose(1, 2).reshape(batch_size, -1, q.shape[1] * head_dim)

        vwe.get_attention_interface = lambda: _sdpa_attn
    if torch.cuda.is_available() and compile_frozen_vision:
        compiled_vision_model = torch.compile(orig_vision_model)
        vwe.get_vlm_model().vision_model = compiled_vision_model

    drop_gen = torch.Generator()
    drop_gen.manual_seed(int(seed) * 1009 + start_step)
    policy.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    step = start_step
    last_log: dict[str, Any] = {}
    while step < total_steps:
        # Transition Stage 1 -> Stage 2 (LoRA on polar attention) cleanly at `step == s1_steps`
        if s2_steps > 0 and active_stage == 1 and step >= s1_steps and policy.polar_branch is not None:
            print(f"[planf:{condition}] === TRANSITIONING TO STAGE 2 (LoRA on polar attention) at step {step} ===", flush=True)
            policy.set_stage(2)
            policy.to(device)
            policy.train()
            active_stage = 2
            opt, train_params = _build_optimizer(policy, tr_cfg, float(tr_cfg["branch_lr_stage2"]))

        try:
            raw_batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            raw_batch = next(data_iter)

        batch = preprocessor(raw_batch)
        n_drop = apply_polar_rgb_dropout_(batch, p_drop=p_drop, generator=drop_gen)

        lr_exp = _cosine_warmup_lr(
            step,
            int(tr_cfg["scheduler_warmup_steps"]),
            int(tr_cfg["scheduler_decay_steps"]),
            float(tr_cfg["expert_lr"]),
            float(tr_cfg["scheduler_decay_lr"]),
        )
        opt.param_groups[0]["lr"] = lr_exp
        if len(opt.param_groups) > 1:
            base_br_lr = float(tr_cfg["branch_lr_stage1"] if active_stage == 1 else tr_cfg["branch_lr_stage2"])
            lr_br = _cosine_warmup_lr(
                step,
                int(tr_cfg["scheduler_warmup_steps"]),
                int(tr_cfg["scheduler_decay_steps"]),
                base_br_lr,
                float(tr_cfg["scheduler_decay_lr"]),
            )
            opt.param_groups[1]["lr"] = lr_br
        else:
            lr_br = 0.0

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            loss, info = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, float(tr_cfg["grad_clip_norm"]))
        opt.step()
        step += 1

        if step == 1 or step % 100 == 0 or step == s1_steps or step == total_steps:
            elapsed = time.perf_counter() - t_start
            sps = (step - start_step) / max(elapsed, 1e-6)
            rec = {
                "step": step,
                "stage": active_stage,
                "lr_expert": round(lr_exp, 7),
                "lr_branch": round(lr_br, 7),
                "steps_per_sec": round(sps, 3),
                "n_dropped": n_drop,
                "loss": round(float(info["loss"]), 5),
                "scale": round(float(info["scale"]), 4),
            }
            last_log = rec
            with metrics_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if step == 1 or step % 500 == 0 or step == s1_steps or step == total_steps:
                print(
                    f"[planf:{condition}:S{active_stage}] step {step}/{total_steps} ({sps:.2f} st/s) | "
                    f"loss={rec['loss']:.4f} | scale={rec['scale']:.3f} drop={n_drop}",
                    flush=True,
                )

        if save_freq > 0 and step % save_freq == 0 and step < total_steps:
            c_dir = ckpt_root / f"step_{step:06d}"
            c_dir.mkdir(parents=True, exist_ok=True)
            vwe.get_vlm_model().vision_model = orig_vision_model
            payload: dict[str, Any] = {
                "step": step,
                "stage": active_stage,
                "base_policy_state_dict": policy.base_policy.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
            }
            if policy.polar_branch is not None:
                payload["polar_branch_state_dict"] = policy.polar_branch.state_dict()
            torch.save(payload, c_dir / "train_state.pt")
            if compiled_vision_model is not None:
                vwe.get_vlm_model().vision_model = compiled_vision_model
            keep_last = int(tr_cfg.get("keep_last_ckpts", 2))
            old_ckpts = sorted([p for p in ckpt_root.glob("step_*") if p.is_dir()])
            for old in old_ckpts[:-keep_last]:
                shutil.rmtree(old, ignore_errors=True)

    # Restore unwrapped modules before final save_pretrained
    vwe.get_attention_interface = orig_get_iface
    vwe.get_vlm_model().vision_model = orig_vision_model
    final_dir = output_dir / "pretrained_model"
    policy.save_pretrained(final_dir, preprocessor=preprocessor, postprocessor=postprocessor)

    total_elapsed = time.perf_counter() - t_start
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    summary = {
        "condition": condition,
        "mode": str(cond_cfg["mode"]),
        "seed": int(seed),
        "stage1_steps": s1_steps,
        "stage2_steps": s2_steps,
        "total_steps": total_steps,
        "batch_size": batch_size,
        "calibrated_scale_init": round(calibrated_scale, 4),
        "elapsed_sec": round(total_elapsed, 2),
        "steps_per_sec": round((total_steps - start_step) / max(total_elapsed, 1e-6), 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "final_metrics": last_log,
        "pretrained_dir": str(final_dir),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
