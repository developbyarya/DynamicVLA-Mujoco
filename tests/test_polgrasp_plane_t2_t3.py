"""Unit tests for Plan E T2 (label bank alignment & fixed derangement) and T3 (PolAdapter & Stage A)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from polgrasp.adapter.label_bank import (
    LabelBankIndex,
    build_pose_seed_shuffle_map,
    downsample_spatial_targets,
)
from polgrasp.adapter.pol_adapter import (
    PolAdapter,
    PolAdapterConfig,
    build_stage_a_donor_row_map,
    compute_aux_physics_loss,
)


def test_pose_seed_shuffle_map_deterministic_and_derangement():
    seeds = list(range(100, 125))
    m1 = build_pose_seed_shuffle_map(seeds, seed=20261222)
    m2 = build_pose_seed_shuffle_map(seeds, seed=20261222)
    assert m1 == m2
    assert set(m1.keys()) == set(seeds)
    assert set(m1.values()) == set(seeds)
    for k, v in m1.items():
        assert k != v


def test_downsample_and_label_bank_alignment():
    h, w = 240, 320
    mask = np.zeros((h, w), dtype=np.int32)
    mask[80:160, 112:208] = 3  # exact 5x6 grid of 16x16 patches
    depth_clean = np.full((h, w), 0.75, dtype=np.float64)
    polar_cam = {
        "mask_mat": mask,
        "depth_clean": depth_clean,
        "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0},
    }
    t = downsample_spatial_targets(polar_cam, out_h=15, out_w=20)
    assert t["normal_map"].shape == (15, 20, 3)
    assert t["depth_map"].shape == (15, 20)
    assert t["obj_mask"].shape == (15, 20)
    assert int(t["obj_mask"].sum()) == 5 * 6
    assert abs(float(t["mean_depth"]) - 0.75) < 1e-5
    assert abs(float(np.linalg.norm(t["mean_normal"])) - 1.0) < 1e-5

    with tempfile.TemporaryDirectory() as td:
        npz_p = Path(td) / "bank.npz"
        n = 12
        np.savez_compressed(
            npz_p,
            episode_index=np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64),
            frame_index=np.array([0, 5, 0, 5, 0, 5, 0, 5, 0, 5, 0, 5], dtype=np.int64),
            pose_seed=np.array([10, 10, 11, 11, 12, 12, 13, 13, 20, 20, 21, 21], dtype=np.int64),
            split_id=np.array([0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2], dtype=np.uint8),
            material_id=np.array([0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2], dtype=np.uint8),
            mesh_id=np.zeros(n, dtype=np.uint8),
            normal_map=np.repeat(t["normal_map"][None], n, axis=0),
            depth_map=np.repeat(t["depth_map"][None], n, axis=0),
            obj_mask=np.repeat(t["obj_mask"][None], n, axis=0),
            mean_normal=np.repeat(t["mean_normal"][None], n, axis=0),
            mean_depth=np.full(n, 0.75, dtype=np.float32),
        )
        bank = LabelBankIndex(npz_p)
        assert len(bank) == n
        assert bank.has(1, 5) and not bank.has(1, 3)
        rec = bank.get(4, 5)
        assert rec is not None and rec["pose_seed"] == 20 and rec["material_id"] == 2

        shuf = {
            "train": {str(k): v for k, v in build_pose_seed_shuffle_map([10, 11, 12, 13], seed=7).items()},
            "val": {},
            "test": {str(k): v for k, v in build_pose_seed_shuffle_map([20, 21], seed=8).items()},
        }
        dmap = build_stage_a_donor_row_map(bank, shuf)
        for i, d in dmap.items():
            assert int(bank.pose_seed[i]) != int(bank.pose_seed[d])
            assert int(bank.split_id[i]) == int(bank.split_id[d])


def test_pol_adapter_shapes_neutral_gate_and_gradients():
    mean = (0.18, 0.51, 0.49)
    std = (0.22, 0.30, 0.28)
    cfg = PolAdapterConfig(vlm_hidden_size=960, gate_init=0.0, in_mean=mean, in_std=std)
    adapter = PolAdapter(cfg)

    # Neutral image equals exact zeros after adapter normalization
    neutral = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1).expand(2, 3, 240, 320).clone()
    normed = adapter.normalize_input(neutral)
    assert float(normed.abs().max().item()) < 1e-6

    # Gate=0 -> exact zero tokens
    x = torch.rand(2, 3, 240, 320)
    toks, aux = adapter(x, return_aux=True)
    assert toks.shape == (2, 16, 960)
    assert float(toks.abs().max().item()) == 0.0
    assert aux is not None
    assert aux["normal_map"].shape == (2, 15, 20, 3)
    assert aux["depth_map"].shape == (2, 15, 20)
    assert aux["mask_logits"].shape == (2, 15, 20)
    assert aux["material_logits"].shape == (2, 3)

    # Nonzero gate -> gradient reaches CNN stem
    with torch.no_grad():
        adapter.gate.fill_(0.25)
    adapter.zero_grad()
    toks2, aux2 = adapter(x, return_aux=True)
    loss = toks2.pow(2).mean()
    loss.backward()
    stem_grad_norm = sum(p.grad.abs().sum().item() for p in adapter.stem.parameters() if p.grad is not None)
    assert stem_grad_norm > 0.0
    assert adapter.gate.grad is not None and abs(float(adapter.gate.grad.item())) > 0.0

    # Aux physics loss backprop
    adapter.zero_grad()
    _, aux3 = adapter(x, return_aux=True)
    tgts = {
        "normal_map": torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 1, 3).expand(2, 15, 20, 3),
        "depth_map": torch.full((2, 15, 20), 0.7),
        "obj_mask": torch.ones((2, 15, 20)),
        "material_id": torch.tensor([0, 2], dtype=torch.long),
    }
    aux_loss, info = compute_aux_physics_loss(aux3, tgts)
    assert np.isfinite(info["aux_total"])
    aux_loss.backward()
    assert sum(p.grad.abs().sum().item() for p in adapter.stem.parameters() if p.grad is not None) > 0.0
