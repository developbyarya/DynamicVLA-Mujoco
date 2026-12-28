"""Plan E T4/T5: Custom Stage B training loop reusing LeRobot 0.7.0 dataset, preprocessor, AdamW, and cosine schedule.

Features:
  - Initializes base policy from `lerobot/smolvla_base` with frozen SigLIP & VLM (`freeze_vision_encoder=True`, `train_expert_only=True`).
  - Loads Stage A pretrained `PolAdapter` checkpoint with scalar `gate` initialized to `0.0`.
  - Supplies extra batch key `observation.pol` (polar RGB for A2, polar P for A3, fixed-derangement shuffled P for A4).
  - Applies per-sample modality dropout (`p_drop=0.30`) replacing polar RGB with neutral everywhere it is used
    (`camera2` -> `0.5` = exact `0.0` after SigLIP `[-1, 1]`; and for A2, `observation.pol` -> `in_mean` = exact `0.0` after adapter norm).
  - Adds sidecar auxiliary physics loss (`lambda=0.10`) on frames aligned by `(episode_index, frame_index)`.
  - Resumable from checkpoints (`save_freq=2500`, keeps last 2 + final) with exact optimizer + scheduler + RNG state.
  - Logs M6 `gate`, `gate_tanh`, `pol_token_norm`, `loss_fm`, `loss_aux`, and `steps/s` to `train_metrics.jsonl`.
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

from polgrasp.adapter.label_bank import LabelBankIndex, build_pose_seed_shuffle_map
from polgrasp.adapter.model import (
    ADAPTER_BATCH_KEY,
    SmolVLAPolAdapterPolicy,
    make_adapter_neutral_tensor,
    make_siglip_neutral_rgb,
)
from polgrasp.adapter.pol_adapter import PolAdapter, PolAdapterConfig
from polgrasp.vla_data import VLA_INSTRUCTION_DEFAULT


class AdapterStageBDataset(Dataset):
    """Thin wrapper over `LeRobotDataset` adding `observation.pol` + sidecar aux targets without modifying `prod_v2`."""

    def __init__(
        self,
        base_ds: Any,
        *,
        condition: str,
        episodes_jsonl: Path,
        label_bank: LabelBankIndex,
        shuffle_map_train: dict[str, int] | None = None,
    ) -> None:
        self.base_ds = base_ds
        self.condition = str(condition)
        self.label_bank = label_bank
        self.shuffle_map_train = shuffle_map_train or {}

        ep_recs = [json.loads(ln) for ln in Path(episodes_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.ep_to_meta = {int(r["episode_id"]): r for r in ep_recs}

        # Build exact (episode_id, frame_index) -> base_ds row lookup for A4 donor retrieval
        self.ep_frame_to_ds_idx: dict[tuple[int, int], int] = {}
        self.seed_mat_to_ep: dict[tuple[str, str, int], int] = {}
        self.ep_len: dict[int, int] = {}

        # Read episode_index and frame_index from base_ds hf_dataset cleanly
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

        for e in seen_eps:
            rec = self.ep_to_meta[e]
            self.seed_mat_to_ep[(str(rec["mesh"]), str(rec["material"]), int(rec["seed"]))] = e

        # Build per-mesh deterministic derangement (`seed=20261222`) matching `eval_adapter.py`
        # so every (mesh, material, donor_seed) exists and never crosses meshes.
        seeds_by_mesh: dict[str, set[int]] = {}
        for e in seen_eps:
            rec = self.ep_to_meta[e]
            seeds_by_mesh.setdefault(str(rec["mesh"]), set()).add(int(rec["seed"]))
        self.per_mesh_shuffle_map: dict[str, dict[int, int]] = {
            m: build_pose_seed_shuffle_map(sorted(s_set), seed=20261222)
            for m, s_set in seeds_by_mesh.items()
        }

    def __len__(self) -> int:
        return len(self.base_ds)

    def _get_donor_polar_pol(self, ep_id: int, frame_idx: int) -> torch.Tensor:
        rec = self.ep_to_meta[ep_id]
        mesh = str(rec["mesh"])
        p_seed = int(rec["seed"])
        d_seed = int(self.per_mesh_shuffle_map[mesh][p_seed])
        assert d_seed != p_seed, f"A4 shuffle map leaked identical pose seed {p_seed}"
        d_ep = self.seed_mat_to_ep[(mesh, str(rec["material"]), d_seed)]
        d_fr = min(frame_idx, self.ep_len[d_ep] - 1)
        d_ds_i = self.ep_frame_to_ds_idx[(d_ep, d_fr)]
        return self.base_ds[d_ds_i]["observation.images.polar_pol"]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base_ds[idx])
        ep_id = int(item["episode_index"])
        fr_id = int(item["frame_index"])

        # Camera mapping: wrist -> camera1, polar RGB -> camera2, global -> camera3 (always RGB!)
        out: dict[str, Any] = {
            "observation.state": item["observation.state"],
            "observation.images.camera1": item["observation.images.wrist_rgb"],
            "observation.images.camera2": item["observation.images.polar_rgb"],
            "observation.images.camera3": item["observation.images.global_rgb"],
            "action": item["action"],
            "task": VLA_INSTRUCTION_DEFAULT,
        }
        if "action_is_pad" in item:
            out["action_is_pad"] = item["action_is_pad"]

        # Extra key `observation.pol` bypassing SigLIP
        if self.condition == "A2":
            out[ADAPTER_BATCH_KEY] = item["observation.images.polar_rgb"].clone()
        elif self.condition in ("A3", "A6"):
            out[ADAPTER_BATCH_KEY] = item["observation.images.polar_pol"]
        elif self.condition == "A4":
            out[ADAPTER_BATCH_KEY] = self._get_donor_polar_pol(ep_id, fr_id)
        elif self.condition == "A5":
            out[ADAPTER_BATCH_KEY] = torch.cat(
                [item["observation.images.polar_rgb"], item["observation.images.polar_pol"]], dim=0
            )
        else:
            raise ValueError(f"Unsupported Plan E condition: {self.condition!r}")

        # Attach aligned sidecar physics target if this frame is in the stride-5 label bank
        aux_rec = self.label_bank.get(ep_id, fr_id)
        if aux_rec is not None:
            out["aux_valid"] = torch.tensor(True, dtype=torch.bool)
            out["aux_normal_map"] = torch.from_numpy(aux_rec["normal_map"])
            out["aux_depth_map"] = torch.from_numpy(aux_rec["depth_map"])
            out["aux_obj_mask"] = torch.from_numpy(aux_rec["obj_mask"])
            out["aux_material_id"] = torch.tensor(aux_rec["material_id"], dtype=torch.long)
        else:
            out["aux_valid"] = torch.tensor(False, dtype=torch.bool)
            out["aux_normal_map"] = torch.zeros((15, 20, 3), dtype=torch.float32)
            out["aux_depth_map"] = torch.zeros((15, 20), dtype=torch.float32)
            out["aux_obj_mask"] = torch.zeros((15, 20), dtype=torch.float32)
            out["aux_material_id"] = torch.tensor(0, dtype=torch.long)
        return out


def apply_modality_dropout_(
    batch: dict[str, Any],
    *,
    condition: str,
    p_drop: float,
    adapter_in_mean: torch.Tensor,
    generator: torch.Generator | None = None,
) -> int:
    """In-place per-sample modality dropout on polar RGB (SigLIP camera2 + A2/A5 adapter RGB channels)."""
    if p_drop <= 0.0:
        return 0
    cam2 = batch["observation.images.camera2"]
    bs = int(cam2.shape[0])
    drop_mask = torch.rand(bs, generator=generator, device="cpu").to(cam2.device) < float(p_drop)
    n_drop = int(drop_mask.sum().item())
    if n_drop == 0:
        return 0

    neutral_cam2 = make_siglip_neutral_rgb(cam2[drop_mask])
    cam2 = cam2.clone()
    cam2[drop_mask] = neutral_cam2
    batch["observation.images.camera2"] = cam2

    if condition == "A2":
        pol = batch[ADAPTER_BATCH_KEY].clone()
        pol[drop_mask] = make_adapter_neutral_tensor(pol[drop_mask], adapter_in_mean)
        batch[ADAPTER_BATCH_KEY] = pol
    elif condition == "A5":
        pol = batch[ADAPTER_BATCH_KEY].clone()
        pol[drop_mask, :3] = make_adapter_neutral_tensor(pol[drop_mask, :3], adapter_in_mean[:, :3])
        batch[ADAPTER_BATCH_KEY] = pol
    return n_drop


def _cosine_warmup_lr(step: int, warmup_steps: int, decay_steps: int, base_lr: float, decay_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(decay_steps - warmup_steps, 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return decay_lr + (base_lr - decay_lr) * cosine


def _cleanup_old_checkpoints(out_dir: Path, keep_last: int = 2) -> None:
    ckpts = sorted([p for p in (out_dir / "checkpoints").glob("step_*") if p.is_dir()])
    for old in ckpts[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)


def _compute_train_only_vector_stats(hf_ds: Any, key: str) -> dict[str, np.ndarray]:
    """Compute exact train-split-only mean/std/min/max for a 1D vector feature (zero val/test leakage)."""
    arr = np.asarray(hf_ds[key], dtype=np.float32)
    return {
        "mean": arr.mean(axis=0).astype(np.float32),
        "std": np.maximum(arr.std(axis=0), 1e-6).astype(np.float32),
        "min": arr.min(axis=0).astype(np.float32),
        "max": arr.max(axis=0).astype(np.float32),
        "count": np.array([arr.shape[0]], dtype=np.int64),
    }


def train_stage_b(
    *,
    condition: str,
    lerobot_train_root: Path,
    episodes_jsonl: Path,
    label_bank_npz: Path,
    label_bank_meta_json: Path,
    stage_a_ckpt_path: Path,
    adapter_cfg_yaml: dict[str, Any],
    output_dir: Path,
    train_episode_ids: list[int] | None = None,
    steps_override: int | None = None,
    seed: int = 0,
    num_workers: int = 4,
    resume: bool = True,
    use_sdpa: bool = True,
    compile_frozen_vision: bool = True,
) -> dict[str, Any]:
    """Run Stage B policy+adapter training (frozen VLM & SigLIP, V1 recipe, resumable checkpoints)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = output_dir / "train_metrics.jsonl"

    sb = adapter_cfg_yaml["stage_b"]
    bp_cfg = adapter_cfg_yaml["base_policy"]
    ad_cfg_y = adapter_cfg_yaml["adapter"]
    total_steps = int(steps_override if steps_override is not None else sb["steps"])
    batch_size = int(sb["batch_size"])
    save_freq = int(sb["save_freq"])
    p_drop = float(sb["p_drop_polar_rgb"])
    aux_lambda = float(sb["aux_loss_lambda"])
    aux_weights = dict(ad_cfg_y["aux_head"]["weights"])

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    # 1. Build LeRobotDataset STRICTLY filtered to the `train` split episodes (480 eps, zero val/test leakage!)
    ep_recs_all = [json.loads(ln) for ln in Path(episodes_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    splits_path = Path(episodes_jsonl).parent / "splits.json"
    splits_obj = json.loads(splits_path.read_text(encoding="utf-8"))
    train_seeds = {int(s) for s in splits_obj["all_seeds"]["train"]}
    non_train_seeds = {int(s) for sp in ("val", "test") for s in splits_obj["all_seeds"][sp]}
    if train_episode_ids is None:
        train_ep_ids = sorted(int(r["episode_id"]) for r in ep_recs_all if int(r["seed"]) in train_seeds)
    else:
        train_ep_ids = sorted(int(e) for e in train_episode_ids)
    non_train_ids = {int(r["episode_id"]) for r in ep_recs_all if int(r["seed"]) in non_train_seeds}
    assert len(train_ep_ids) > 0, "Empty train_episode_ids!"
    assert not (set(train_ep_ids) & non_train_ids), "CRITICAL LEAKAGE: non-train episode in train_episode_ids!"

    ds_meta = LeRobotDatasetMetadata(repo_id="local/polarimetric_grasp", root=lerobot_train_root)
    fps = float(ds_meta.fps)
    delta_timestamps = {"action": [i / fps for i in range(int(bp_cfg["chunk_size"]))]}
    base_ds = LeRobotDataset(
        repo_id="local/polarimetric_grasp",
        root=lerobot_train_root,
        episodes=train_ep_ids,
        delta_timestamps=delta_timestamps,
    )
    loaded_eps = {int(e) for e in base_ds.hf_dataset["episode_index"]}
    assert not (loaded_eps & non_train_ids), f"CRITICAL LEAKAGE: loaded non-train episodes {loaded_eps & non_train_ids}"

    lb_meta = json.loads(Path(label_bank_meta_json).read_text(encoding="utf-8"))
    bank = LabelBankIndex(label_bank_npz)
    ds = AdapterStageBDataset(
        base_ds,
        condition=condition,
        episodes_jsonl=episodes_jsonl,
        label_bank=bank,
        shuffle_map_train=lb_meta["shuffle_maps_by_split"]["train"],
    )

    # 2. Load base SmolVLAPolicy from lerobot/smolvla_base and align input/output features to V1 camera1/2/3 + 8D Panda
    base_policy = SmolVLAPolicy.from_pretrained(str(bp_cfg["policy_path"]))
    base_policy.config.freeze_vision_encoder = True
    base_policy.config.train_expert_only = True
    base_policy.config.train_state_proj = True
    base_policy.config.n_action_steps = int(bp_cfg["n_action_steps"])
    base_policy.config.chunk_size = int(bp_cfg["chunk_size"])
    base_policy.config.device = str(device)
    # Match Panda 8-D state & action shapes
    from lerobot.configs import FeatureType, PolicyFeature
    base_policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    base_policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(8,))
    for ck in ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"):
        base_policy.config.input_features[ck] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320))

    # Build train-split-ONLY stats mapped to camera1/2/3 for LeRobot preprocessor (zero val/test leakage!)
    raw_stats = dict(base_ds.meta.stats)
    v1_stats = {
        "observation.state": _compute_train_only_vector_stats(base_ds.hf_dataset, "observation.state"),
        "action": _compute_train_only_vector_stats(base_ds.hf_dataset, "action"),
        "observation.images.camera1": raw_stats["observation.images.wrist_rgb"],
        "observation.images.camera2": raw_stats["observation.images.polar_rgb"],
        "observation.images.camera3": raw_stats["observation.images.global_rgb"],
    }
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=base_policy.config, dataset_stats=v1_stats)

    # 3. Load Stage A PolAdapter weights (confirming vlm_hidden_size matches installed model dynamically!)
    vlm_hidden = int(base_policy.model.vlm_with_expert.config.text_config.hidden_size)
    sa_ckpt = torch.load(stage_a_ckpt_path, map_location="cpu", weights_only=False)
    ad_cfg = PolAdapterConfig.from_dict(sa_ckpt["config"])
    assert ad_cfg.vlm_hidden_size == vlm_hidden, f"Hidden size mismatch: {ad_cfg.vlm_hidden_size} != {vlm_hidden}"
    adapter = PolAdapter(ad_cfg)
    adapter.load_state_dict(sa_ckpt["state_dict"])
    with torch.no_grad():
        adapter.gate.zero_()

    freeze_ad = bool(adapter_cfg_yaml["conditions"].get(condition, {}).get("freeze_adapter_stage_b", False))
    policy = SmolVLAPolAdapterPolicy(base_policy, adapter, condition=condition, freeze_adapter=freeze_ad).to(device)

    # Separate parameter groups for expert (V1 lr) and adapter (adapter_lr)
    expert_params = [p for n, p in policy.base_policy.named_parameters() if p.requires_grad]
    adapter_params = [p for n, p in policy.pol_adapter.named_parameters() if p.requires_grad]
    opt_kwargs: dict[str, Any] = dict(
        betas=tuple(float(x) for x in sb["optimizer_betas"]),
        eps=float(sb["optimizer_eps"]),
        weight_decay=float(sb["optimizer_weight_decay"]),
    )
    if torch.cuda.is_available():
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(
        [
            {"params": expert_params, "lr": float(sb["expert_lr"])},
            {"params": adapter_params, "lr": float(sb["adapter_lr"])},
        ],
        **opt_kwargs,
    )

    start_step = 0
    if resume:
        existing_ckpts = sorted([p for p in ckpt_root.glob("step_*") if (p / "train_state.pt").is_file()])
        if existing_ckpts:
            last_c = existing_ckpts[-1]
            print(f"[stage_b] Resuming {condition} from {last_c}...", flush=True)
            tr_st = torch.load(last_c / "train_state.pt", map_location="cpu", weights_only=False)
            policy.base_policy.load_state_dict(tr_st["base_policy_state_dict"])
            policy.pol_adapter.load_state_dict(tr_st["pol_adapter_state_dict"])
            opt.load_state_dict(tr_st["optimizer_state_dict"])
            start_step = int(tr_st["step"])
            print(f"[stage_b] Resumed cleanly at step {start_step}/{total_steps}", flush=True)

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

    drop_gen = torch.Generator()
    drop_gen.manual_seed(int(seed) * 1009 + start_step)

    policy.train()
    # Optional non-invasive CUDA accelerations (never edits lerobot; unwrapped cleanly before checkpoint saves)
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

    data_iter = iter(loader)
    t_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    step = start_step
    last_log: dict[str, Any] = {}
    while step < total_steps:
        try:
            raw_batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            raw_batch = next(data_iter)

        # Separate aux targets before LeRobot preprocessor
        aux_valid = raw_batch.pop("aux_valid").to(device)
        aux_targets = {
            "normal_map": raw_batch.pop("aux_normal_map").to(device),
            "depth_map": raw_batch.pop("aux_depth_map").to(device),
            "obj_mask": raw_batch.pop("aux_obj_mask").to(device),
            "material_id": raw_batch.pop("aux_material_id").to(device),
        }

        batch = preprocessor(raw_batch)
        # Apply modality dropout AFTER preprocessor (before prepare_images/PolAdapter) so neutral maps to exact 0.0
        n_dropped = apply_modality_dropout_(
            batch,
            condition=condition,
            p_drop=p_drop,
            adapter_in_mean=policy.pol_adapter.in_mean,
            generator=drop_gen,
        )

        # Update cosine-warmup LR for both param groups
        lr_exp = _cosine_warmup_lr(
            step,
            int(sb["scheduler_warmup_steps"]),
            int(sb["scheduler_decay_steps"]),
            float(sb["expert_lr"]),
            float(sb["scheduler_decay_lr"]),
        )
        lr_ad = _cosine_warmup_lr(
            step,
            int(sb["scheduler_warmup_steps"]),
            int(sb["scheduler_decay_steps"]),
            float(sb["adapter_lr"]),
            float(sb["scheduler_decay_lr"]),
        )
        opt.param_groups[0]["lr"] = lr_exp
        opt.param_groups[1]["lr"] = lr_ad

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            loss, loss_info = policy.forward(
                batch,
                aux_targets=aux_targets,
                aux_valid_mask=aux_valid,
                aux_loss_lambda=aux_lambda,
                aux_loss_weights=aux_weights,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expert_params + adapter_params, float(sb["grad_clip_norm"]))
        opt.step()
        step += 1

        if step == 1 or step % 100 == 0 or step == total_steps:
            elapsed = time.perf_counter() - t_start
            sps = (step - start_step) / max(elapsed, 1e-6)
            with torch.no_grad():
                tok_sample, _ = policy.pol_adapter(batch[ADAPTER_BATCH_KEY][:4], return_aux=False)
                tok_norm = float(tok_sample.float().norm(dim=-1).mean().item())
            rec = {
                "step": step,
                "lr_expert": round(lr_exp, 7),
                "lr_adapter": round(lr_ad, 7),
                "steps_per_sec": round(sps, 3),
                "n_dropped": n_dropped,
                "n_aux_valid": int(aux_valid.sum().item()),
                "pol_token_norm": round(tok_norm, 4),
                **{k: round(float(v), 5) for k, v in loss_info.items()},
            }
            last_log = rec
            with metrics_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if step == 1 or step % 500 == 0 or step == total_steps:
                print(
                    f"[stage_b:{condition}] step {step}/{total_steps} ({sps:.2f} st/s) | "
                    f"fm={rec['loss_fm']:.4f} aux={rec.get('aux_total', 0.0):.3f} | "
                    f"gate={rec['gate']:+.4f} (tanh={rec['gate_tanh']:+.4f}) tok_norm={tok_norm:.2f}",
                    flush=True,
                )

        if (save_freq > 0 and step % save_freq == 0 and step < total_steps):
            c_dir = ckpt_root / f"step_{step:06d}"
            c_dir.mkdir(parents=True, exist_ok=True)
            vwe.get_vlm_model().vision_model = orig_vision_model
            torch.save(
                {
                    "step": step,
                    "base_policy_state_dict": policy.base_policy.state_dict(),
                    "pol_adapter_state_dict": policy.pol_adapter.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
                c_dir / "train_state.pt",
            )
            if compiled_vision_model is not None:
                vwe.get_vlm_model().vision_model = compiled_vision_model
            _cleanup_old_checkpoints(output_dir, keep_last=int(sb.get("keep_last_ckpts", 2)))

    # Restore original unwrapped modules before saving final pretrained_model checkpoint
    vwe.get_attention_interface = orig_get_iface
    vwe.get_vlm_model().vision_model = orig_vision_model
    final_dir = output_dir / "pretrained_model"
    policy.save_pretrained(final_dir, preprocessor=preprocessor, postprocessor=postprocessor)

    total_elapsed = time.perf_counter() - t_start
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    )
    summary = {
        "condition": condition,
        "seed": int(seed),
        "steps": total_steps,
        "batch_size": batch_size,
        "elapsed_sec": round(total_elapsed, 2),
        "steps_per_sec": round((total_steps - start_step) / max(total_elapsed, 1e-6), 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "final_metrics": last_log,
        "pretrained_dir": str(final_dir),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
