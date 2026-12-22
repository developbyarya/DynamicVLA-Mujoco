"""Plan E: PolAdapter CNN stem, prefix token projector, auxiliary physics head, and Stage A trainer.

Architecture (frozen in config/adapter.yaml):
  - Input: P = [DoLP, 0.5*sin2theta+0.5, 0.5*cos2theta+0.5] (or polar RGB for A2) in [0, 1] float32
  - Explicit per-channel normalization `(x - in_mean) / in_std` using frozen training-split stats
    (so neutral image = `in_mean` maps to exact 0.0 after normalization)
  - 4 strided 3x3 conv blocks (stride=2), GroupNorm(8), GELU, channels 32-64-128-128
    On 240x320 input -> exact spatial feature map (B, 128, 15, 20)
  - Prefix branch: AdaptiveAvgPool2d((4, 4)) -> 16 tokens -> Linear(128, vlm_hidden_size)
    + learned pos_emb (1, 16, D) + learned type_emb (1, 1, D), optionally scaled by sqrt(D),
    multiplied by scalar `torch.tanh(gate)` initialized to exact 0.0
  - Auxiliary physics head (Stage A & Stage B lambda=0.1; never used at inference):
    dense normal (cosine loss), dense depth (L1), dense object mask (BCE), pooled 3-class material (CE)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score


@dataclass
class PolAdapterConfig:
    in_channels: int = 3
    stem_channels: tuple[int, ...] = (32, 64, 128, 128)
    num_groups: int = 8
    pool_grid: tuple[int, int] = (4, 4)
    vlm_hidden_size: int = 960
    gate_init: float = 0.0
    token_scale_sqrt_d: bool = True
    in_mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    in_std: tuple[float, ...] = (0.25, 0.25, 0.25)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stem_channels"] = list(self.stem_channels)
        d["pool_grid"] = list(self.pool_grid)
        d["in_mean"] = list(self.in_mean)
        d["in_std"] = list(self.in_std)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PolAdapterConfig":
        return cls(
            in_channels=int(d["in_channels"]),
            stem_channels=tuple(int(x) for x in d["stem_channels"]),
            num_groups=int(d.get("num_groups", 8)),
            pool_grid=(int(d["pool_grid"][0]), int(d["pool_grid"][1])),
            vlm_hidden_size=int(d["vlm_hidden_size"]),
            gate_init=float(d.get("gate_init", 0.0)),
            token_scale_sqrt_d=bool(d.get("token_scale_sqrt_d", True)),
            in_mean=tuple(float(x) for x in d["in_mean"]),
            in_std=tuple(float(x) for x in d["in_std"]),
        )


class PolAdapter(nn.Module):
    """Lightweight polarization CNN side-channel + prefix token projector + aux physics head."""

    def __init__(self, cfg: PolAdapterConfig) -> None:
        super().__init__()
        self.cfg = cfg

        mean_t = torch.tensor(cfg.in_mean, dtype=torch.float32).view(1, cfg.in_channels, 1, 1)
        std_t = torch.tensor(cfg.in_std, dtype=torch.float32).view(1, cfg.in_channels, 1, 1).clamp_min(1e-6)
        self.register_buffer("in_mean", mean_t)
        self.register_buffer("in_std", std_t)

        # 4 strided conv blocks: 240x320 -> 120x160 -> 60x80 -> 30x40 -> 15x20
        layers: list[nn.Module] = []
        c_in = cfg.in_channels
        for c_out in cfg.stem_channels:
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False))
            layers.append(nn.GroupNorm(num_groups=min(cfg.num_groups, c_out), num_channels=c_out))
            layers.append(nn.GELU())
            c_in = c_out
        self.stem = nn.Sequential(*layers)
        feat_dim = cfg.stem_channels[-1]

        # Prefix token projection branch (4x4 = 16 tokens -> vlm_hidden_size)
        n_tok = cfg.pool_grid[0] * cfg.pool_grid[1]
        self.pool = nn.AdaptiveAvgPool2d(cfg.pool_grid)
        self.token_proj = nn.Linear(feat_dim, cfg.vlm_hidden_size)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tok, cfg.vlm_hidden_size) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(1, 1, cfg.vlm_hidden_size) * 0.02)
        self.gate = nn.Parameter(torch.tensor(float(cfg.gate_init), dtype=torch.float32))

        # Auxiliary physics head (Stage A & Stage B aux loss only; never enters policy inference)
        self.aux_spatial = nn.Sequential(
            nn.Conv2d(feat_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.GELU(),
            nn.Conv2d(64, 5, kernel_size=1),  # [nx, ny, nz, depth_m, mask_logit]
        )
        self.aux_material = nn.Linear(feat_dim, 3)

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize `[0, 1]` (or `[0, 255]` uint8) BCHW input using frozen training-split mean/std."""
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        elif x.max().detach().item() > 1.5:
            x = x.float() / 255.0
        else:
            x = x.float()
        return (x - self.in_mean.to(x.device, x.dtype)) / self.in_std.to(x.device, x.dtype)

    def forward_stem(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.normalize_input(x)
        return self.stem(x_norm)  # (B, 128, 15, 20) on 240x320

    def forward_aux(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict dense normal (unit), depth (positive meters), mask logits, and 3-way material logits."""
        sp = self.aux_spatial(feat)  # (B, 5, H', W')
        n_raw = sp[:, 0:3, :, :]
        n_unit = F.normalize(n_raw, dim=1, eps=1e-6)
        depth_m = F.softplus(sp[:, 3, :, :])
        mask_logits = sp[:, 4, :, :]
        pooled = feat.mean(dim=(2, 3))
        mat_logits = self.aux_material(pooled)
        return {
            "normal_map": n_unit.permute(0, 2, 3, 1),  # (B, H', W', 3)
            "depth_map": depth_m,                      # (B, H', W')
            "mask_logits": mask_logits,                # (B, H', W')
            "material_logits": mat_logits,             # (B, 3)
        }

    def forward_tokens(self, feat: torch.Tensor) -> torch.Tensor:
        """Produce 16 gated prefix tokens of shape `(B, 16, vlm_hidden_size)`."""
        grid = self.pool(feat)  # (B, 128, 4, 4)
        flat = grid.flatten(2).transpose(1, 2)  # (B, 16, 128)
        tok = self.token_proj(flat) + self.pos_emb + self.type_emb
        if self.cfg.token_scale_sqrt_d:
            tok = tok * math.sqrt(self.cfg.vlm_hidden_size)
        return torch.tanh(self.gate) * tok

    def forward(self, x: torch.Tensor, *, return_aux: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        feat = self.forward_stem(x)
        tokens = self.forward_tokens(feat)
        aux = self.forward_aux(feat) if return_aux else None
        return tokens, aux


def compute_aux_physics_loss(
    aux_pred: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    *,
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Stage A / Stage B auxiliary physics loss (normal cosine + depth L1 + mask BCE + material CE)."""
    w = weights or {"normal": 1.0, "depth": 1.0, "mask": 1.0, "material": 0.5}

    gt_mask = targets["obj_mask"].float()  # (B, H', W')
    mask_denom = gt_mask.sum().clamp_min(1.0)

    # 1. Surface normal cosine loss inside object mask
    pred_n = aux_pred["normal_map"]
    gt_n = F.normalize(targets["normal_map"].float(), dim=-1, eps=1e-6)
    cos_sim = (pred_n * gt_n).sum(dim=-1).clamp(-1.0, 1.0)
    loss_normal = ((1.0 - cos_sim) * gt_mask).sum() / mask_denom

    # 2. Clean depth L1 loss inside object mask
    loss_depth = (torch.abs(aux_pred["depth_map"] - targets["depth_map"].float()) * gt_mask).sum() / mask_denom

    # 3. Binary object mask BCE (positive-weighted slightly since object occupies ~3% of frame)
    pos_weight = torch.tensor(10.0, device=gt_mask.device, dtype=gt_mask.dtype)
    loss_mask = F.binary_cross_entropy_with_logits(aux_pred["mask_logits"], gt_mask, pos_weight=pos_weight)

    # 4. 3-way material class CE
    loss_mat = F.cross_entropy(aux_pred["material_logits"], targets["material_id"].long())

    total = (
        float(w["normal"]) * loss_normal
        + float(w["depth"]) * loss_depth
        + float(w["mask"]) * loss_mask
        + float(w["material"]) * loss_mat
    )
    info = {
        "aux_total": float(total.detach().item()),
        "aux_normal": float(loss_normal.detach().item()),
        "aux_depth": float(loss_depth.detach().item()),
        "aux_mask": float(loss_mask.detach().item()),
        "aux_material": float(loss_mat.detach().item()),
    }
    return total, info


@torch.no_grad()
def evaluate_stage_a_split(
    adapter: PolAdapter,
    images_hwc_u8: np.ndarray,
    bank: Any,
    indices: np.ndarray,
    *,
    donor_row_map: dict[int, int] | None = None,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, float]:
    """Evaluate Stage A adapter on val/test split with M5-compatible object-mean normal R2/cos, depth R2, mask IoU, material acc."""
    adapter.eval()
    pred_mean_n, gt_mean_n = [], []
    pred_mean_d, gt_mean_d = [], []
    pred_mat, gt_mat = [], []
    dense_cos_vals = []
    inter_total, union_total = 0.0, 0.0

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        src_idx = np.array([donor_row_map[int(i)] for i in batch_idx], dtype=np.int64) if donor_row_map is not None else batch_idx
        imgs = np.stack([images_hwc_u8[i] for i in src_idx], axis=0)
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)
        feat = adapter.forward_stem(x)
        aux = adapter.forward_aux(feat)

        p_n = aux["normal_map"].cpu().numpy()   # (B, 15, 20, 3)
        p_d = aux["depth_map"].cpu().numpy()    # (B, 15, 20)
        p_m = (torch.sigmoid(aux["mask_logits"]).cpu().numpy() >= 0.5)
        p_cls = aux["material_logits"].argmax(dim=-1).cpu().numpy()

        for b_i, row_i in enumerate(batch_idx):
            g_mask = bank.obj_mask[row_i] > 0
            g_n_map = bank.normal_map[row_i].astype(np.float32)
            if np.any(g_mask):
                mn_p = p_n[b_i][g_mask].mean(axis=0)
                mn_p = mn_p / (np.linalg.norm(mn_p) + 1e-9)
                md_p = float(p_d[b_i][g_mask].mean())
                cs = np.sum(p_n[b_i][g_mask] * g_n_map[g_mask], axis=-1)
                dense_cos_vals.append(float(np.mean(cs)))
            else:
                mn_p = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                md_p = float(p_d[b_i].mean())

            pred_mean_n.append(mn_p)
            gt_mean_n.append(bank.mean_normal[row_i].astype(np.float32))
            pred_mean_d.append(md_p)
            gt_mean_d.append(float(bank.mean_depth[row_i]))
            pred_mat.append(int(p_cls[b_i]))
            gt_mat.append(int(bank.material_id[row_i]))

            inter_total += float(np.logical_and(p_m[b_i], g_mask).sum())
            union_total += float(np.logical_or(p_m[b_i], g_mask).sum())

    pn = np.asarray(pred_mean_n, dtype=np.float64)
    gn = np.asarray(gt_mean_n, dtype=np.float64)
    pd = np.asarray(pred_mean_d, dtype=np.float64)
    gd = np.asarray(gt_mean_d, dtype=np.float64)
    n_cos = float(np.mean(np.sum(pn * gn, axis=-1)))
    n_r2 = float(r2_score(gn, pn))
    d_r2 = float(r2_score(gd, pd))
    d_mae = float(mean_absolute_error(gd, pd))
    m_iou = float(inter_total / max(union_total, 1.0))
    m_acc = float(accuracy_score(gt_mat, pred_mat))
    m_f1 = float(f1_score(gt_mat, pred_mat, average="macro"))

    return {
        "n_samples": int(len(indices)),
        "mean_object_normal_r2": round(n_r2, 4),
        "mean_object_normal_cos": round(n_cos, 4),
        "dense_normal_cos": round(float(np.mean(dense_cos_vals)) if dense_cos_vals else 0.0, 4),
        "mean_object_depth_r2": round(d_r2, 4),
        "mean_object_depth_mae_m": round(d_mae, 5),
        "mask_iou": round(m_iou, 4),
        "material_accuracy": round(m_acc, 4),
        "material_macro_f1": round(m_f1, 4),
    }


def build_stage_a_donor_row_map(bank: Any, shuffle_maps_by_split: dict[str, dict[str, int]]) -> dict[int, int]:
    """Map every row index `i` in `bank` to a donor row with the same `(mesh_id, material_id, frame_index)` but shuffled `pose_seed`."""
    id_to_split = {0: "train", 1: "val", 2: "test"}
    # Lookup by (split_id, mesh_id, material_id, pose_seed, frame_index) -> row_i
    exact_lookup: dict[tuple[int, int, int, int, int], int] = {}
    by_seed_fallback: dict[tuple[int, int, int, int], list[int]] = {}
    for i in range(len(bank)):
        sp, ms, mt, ps, fi = (
            int(bank.split_id[i]),
            int(bank.mesh_id[i]),
            int(bank.material_id[i]),
            int(bank.pose_seed[i]),
            int(bank.frame_index[i]),
        )
        exact_lookup[(sp, ms, mt, ps, fi)] = i
        by_seed_fallback.setdefault((sp, ms, mt, ps), []).append(i)

    donor_map: dict[int, int] = {}
    for i in range(len(bank)):
        sp = int(bank.split_id[i])
        ms = int(bank.mesh_id[i])
        mt = int(bank.material_id[i])
        ps = int(bank.pose_seed[i])
        fi = int(bank.frame_index[i])
        sp_name = id_to_split[sp]
        d_seed = int(shuffle_maps_by_split[sp_name][str(ps)])
        assert d_seed != ps, f"Shuffle map leaked identical pose seed {ps}"
        row_d = exact_lookup.get((sp, ms, mt, d_seed, fi))
        if row_d is None:
            cands = by_seed_fallback.get((sp, ms, mt, d_seed))
            if not cands:
                # Fallback to any material with same shuffled pose seed in same split
                cands = [r for k, r in exact_lookup.items() if k[0] == sp and k[3] == d_seed]
            row_d = cands[fi % len(cands)]
        assert int(bank.pose_seed[row_d]) != ps
        donor_map[i] = int(row_d)
    return donor_map


def train_stage_a_adapter(
    *,
    condition: str,
    images_hwc_u8: np.ndarray,
    bank: Any,
    in_mean: tuple[float, ...],
    in_std: tuple[float, ...],
    adapter_cfg_yaml: dict[str, Any],
    donor_row_map: dict[int, int] | None,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train Stage A (CNN stem + aux head, no policy) on train split, select best checkpoint on val, evaluate on test."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ad_y = adapter_cfg_yaml["adapter"]
    sa_y = adapter_cfg_yaml["stage_a"]
    seed = int(sa_y["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = PolAdapterConfig(
        in_channels=len(in_mean),
        stem_channels=tuple(int(c) for c in ad_y["stem_channels"]),
        num_groups=int(ad_y["num_groups"]),
        pool_grid=(int(ad_y["pool_grid"][0]), int(ad_y["pool_grid"][1])),
        vlm_hidden_size=int(ad_y["vlm_hidden_size"]),
        gate_init=float(ad_y["gate_init"]),
        token_scale_sqrt_d=bool(ad_y["token_scale_sqrt_d"]),
        in_mean=tuple(float(x) for x in in_mean),
        in_std=tuple(float(x) for x in in_std),
    )
    adapter = PolAdapter(cfg).to(device)
    # Train stem + aux_head only in Stage A (keep gate=0.0 untouched!)
    adapter.gate.requires_grad_(False)
    trainable = [p for p in adapter.parameters() if p.requires_grad]

    epochs = int(sa_y["epochs"])
    batch_size = int(sa_y["batch_size"])
    opt = torch.optim.AdamW(trainable, lr=float(sa_y["lr"]), weight_decay=float(sa_y["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(sa_y["lr"]) * 0.05)
    loss_weights = dict(ad_y["aux_head"]["weights"])

    tr_idx = bank.split_indices("train")
    va_idx = bank.split_indices("val")
    te_idx = bank.split_indices("test")

    rng = np.random.default_rng(seed)
    best_val_score = -1e9
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    best_ckpt = out_dir / f"stage_a_{condition}.pt"

    for ep in range(1, epochs + 1):
        adapter.train()
        perm = rng.permutation(tr_idx)
        ep_losses = []
        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            src_idx = np.array([donor_row_map[int(i)] for i in b_idx], dtype=np.int64) if donor_row_map is not None else b_idx
            imgs = np.stack([images_hwc_u8[i] for i in src_idx], axis=0)
            x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device)
            tgts = {
                "normal_map": torch.from_numpy(bank.normal_map[b_idx].astype(np.float32)).to(device),
                "depth_map": torch.from_numpy(bank.depth_map[b_idx].astype(np.float32)).to(device),
                "obj_mask": torch.from_numpy(bank.obj_mask[b_idx].astype(np.float32)).to(device),
                "material_id": torch.from_numpy(bank.material_id[b_idx].astype(np.int64)).to(device),
            }
            opt.zero_grad(set_to_none=True)
            feat = adapter.forward_stem(x)
            aux = adapter.forward_aux(feat)
            loss, _ = compute_aux_physics_loss(aux, tgts, weights=loss_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            val_m = evaluate_stage_a_split(adapter, images_hwc_u8, bank, va_idx, donor_row_map=donor_row_map, device=device)
            # Composite validation score (normal R2 + depth R2 + mask IoU + material acc)
            score = (
                val_m["mean_object_normal_r2"]
                + val_m["mean_object_depth_r2"]
                + val_m["mask_iou"]
                + val_m["material_accuracy"]
            )
            history.append({"epoch": ep, "train_loss": round(float(np.mean(ep_losses)), 4), "val": val_m})
            if score > best_val_score:
                best_val_score = score
                best_epoch = ep
                best_val_metrics = val_m
                # Guarantee gate remains exact 0.0 in Stage A checkpoint
                with torch.no_grad():
                    adapter.gate.zero_()
                torch.save({"config": cfg.to_dict(), "state_dict": adapter.state_dict(), "condition": condition, "epoch": ep}, best_ckpt)

    # Reload best val checkpoint and evaluate strictly once on held-out test split
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    adapter.load_state_dict(ckpt["state_dict"])
    test_m = evaluate_stage_a_split(adapter, images_hwc_u8, bank, te_idx, donor_row_map=donor_row_map, device=device)
    (out_dir / f"stage_a_{condition}_config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")

    return {
        "condition": condition,
        "best_epoch": best_epoch,
        "checkpoint": str(best_ckpt),
        "val_metrics": best_val_metrics,
        "test_metrics": test_m,
        "history": history,
    }
