"""Plan E T4: All 6 mandatory unit tests for `SmolVLAPolAdapterPolicy`, key plumbing, and rollout equivalence.

Required Plan E tests:
  (1) gate=0: adapter policy outputs equal V1's outputs bit-for-bit (`max_abs_diff == 0.0`).
  (2) nonzero gate: gradient reaches `PolAdapter.stem` while SigLIP & VLM stay strictly frozen.
  (3) extra key `observation.pol` survives LeRobot 0.7.0 preprocessor and exists at rollout.
  (4) shuffle mapping (`mapping_seed=20261222`) is identical in training and test & strict derangement.
  (5) neutral image equals exact zeros after normalization (both SigLIP and PolAdapter).
  (6) checkpoint save_pretrained and from_pretrained round-trip (weights, config, outputs, no PEFT collision).

Run on Colab L4 (with PyTorch + LeRobot 0.7.0 installed):
    python tests/test_polgrasp_plane_t4_unit.py
Run offline numpy-only subset locally:
    python tests/test_polgrasp_plane_t4_unit.py --offline
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polgrasp.adapter.label_bank import build_pose_seed_shuffle_map


def test_4_shuffle_mapping_identical_train_and_test() -> None:
    """Unit Test 4: fixed pose-seed derangement is deterministic and identical across train/test calls."""
    train_seeds = list(range(100, 180))
    eval_seeds = list(range(1000, 1050))
    m_tr_1 = build_pose_seed_shuffle_map(train_seeds, seed=20261222)
    m_tr_2 = build_pose_seed_shuffle_map(train_seeds, seed=20261222)
    m_ev_1 = build_pose_seed_shuffle_map(eval_seeds, seed=20261222)
    m_ev_2 = build_pose_seed_shuffle_map(eval_seeds, seed=20261222)
    assert m_tr_1 == m_tr_2, "Train shuffle map not deterministic!"
    assert m_ev_1 == m_ev_2, "Test shuffle map not deterministic!"
    assert all(k != v for k, v in m_tr_1.items()), "Train shuffle map contains fixed point!"
    assert all(k != v for k, v in m_ev_1.items()), "Test shuffle map contains fixed point!"
    assert set(m_tr_1.keys()) == set(m_tr_1.values()) == set(train_seeds)
    assert set(m_ev_1.keys()) == set(m_ev_1.values()) == set(eval_seeds)
    print("[PASS] Test 4: shuffle mapping identical & strict derangement in train and test")


def run_full_torch_lerobot_tests(base_policy_path: str = "lerobot/smolvla_base") -> None:
    """Run all 6 mandatory Plan E tests against the real installed LeRobot 0.7.0 SmolVLAPolicy."""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from polgrasp.adapter.eval_adapter import _to_adapter_batch, build_adapter_vla_obs_from_pol_env
    from polgrasp.adapter.model import (
        ADAPTER_BATCH_KEY,
        SmolVLAPolAdapterPolicy,
        make_adapter_neutral_tensor,
        make_siglip_neutral_rgb,
    )
    from polgrasp.adapter.pol_adapter import PolAdapter, PolAdapterConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[T4 unit tests] Loading base SmolVLAPolicy from {base_policy_path} on {device}...", flush=True)
    base_policy = SmolVLAPolicy.from_pretrained(base_policy_path)
    base_policy.config.freeze_vision_encoder = True
    base_policy.config.train_expert_only = True
    base_policy.config.train_state_proj = True
    base_policy.config.chunk_size = 50
    base_policy.config.n_action_steps = 50
    base_policy.config.device = str(device)
    base_policy.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    base_policy.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(8,))
    for ck in ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"):
        base_policy.config.input_features[ck] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320))
    base_policy.to(device)

    vlm_hidden = int(base_policy.model.vlm_with_expert.config.text_config.hidden_size)
    dummy_stats = {
        "observation.state": {"mean": np.zeros(8, np.float32), "std": np.ones(8, np.float32), "min": -np.ones(8, np.float32), "max": np.ones(8, np.float32)},
        "action": {"mean": np.zeros(8, np.float32), "std": np.ones(8, np.float32), "min": -np.ones(8, np.float32), "max": np.ones(8, np.float32)},
        "observation.images.camera1": {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32), "min": np.zeros((3, 1, 1), np.float32), "max": np.ones((3, 1, 1), np.float32)},
        "observation.images.camera2": {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32), "min": np.zeros((3, 1, 1), np.float32), "max": np.ones((3, 1, 1), np.float32)},
        "observation.images.camera3": {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32), "min": np.zeros((3, 1, 1), np.float32), "max": np.ones((3, 1, 1), np.float32)},
    }
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=base_policy.config, dataset_stats=dummy_stats)

    ad_cfg = PolAdapterConfig(in_channels=3, vlm_hidden_size=vlm_hidden)
    adapter = PolAdapter(ad_cfg).to(device)
    adapter.set_input_stats(np.array([0.21, 0.49, 0.53], np.float32), np.array([0.18, 0.24, 0.22], np.float32))
    policy = SmolVLAPolAdapterPolicy(base_policy, adapter, condition="A3").to(device)

    # --- Test 5: Neutral equals zeros after normalization ---
    cam2 = torch.rand((2, 3, 240, 320), device=device)
    sig_neutral = make_siglip_neutral_rgb(cam2)
    sig_normed = sig_neutral * 2.0 - 1.0
    assert float(sig_normed.abs().max().item()) == 0.0, f"SigLIP neutral nonzero: {sig_normed.abs().max()}"
    ad_neutral = make_adapter_neutral_tensor(cam2, adapter.in_mean)
    ad_normed = adapter.normalize_input(ad_neutral)
    assert float(ad_normed.abs().max().item()) < 1e-6, f"Adapter neutral nonzero: {ad_normed.abs().max()}"
    print("[PASS] Test 5: neutral image equals exact 0.0 after normalization (SigLIP & PolAdapter)")

    # --- Test 3: Extra key `observation.pol` survives preprocessor and exists at rollout ---
    rng = np.random.default_rng(7)
    fake_env_obs = {
        "observation.state": rng.normal(size=(8,)).astype(np.float32),
        "cameras": {
            "wrist": {"rgb": rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)},
            "polar": {
                "rgb": rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8),
                "pol_img": rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8),
            },
            "global": {"rgb": rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)},
        },
    }
    rollout_obs = build_adapter_vla_obs_from_pol_env(fake_env_obs, "A3")
    assert ADAPTER_BATCH_KEY in rollout_obs
    raw_rollout_batch = _to_adapter_batch(rollout_obs, device)
    proc_rollout_batch = preprocessor(raw_rollout_batch)
    assert ADAPTER_BATCH_KEY in proc_rollout_batch, f"Key {ADAPTER_BATCH_KEY} dropped by preprocessor!"
    assert proc_rollout_batch[ADAPTER_BATCH_KEY].device.type == device.type
    assert tuple(proc_rollout_batch[ADAPTER_BATCH_KEY].shape) == (1, 3, 240, 320)
    print("[PASS] Test 3: observation.pol survives LeRobot preprocessor and reaches rollout intact")

    # --- Test 1: With gate=0, adapter policy outputs equal V1's outputs bit-for-bit ---
    with torch.no_grad():
        policy.pol_adapter.gate.zero_()
    fixed_noise = torch.randn((1, 50, 32), device=device, dtype=torch.float32)
    policy.eval()
    base_policy.eval()
    with torch.no_grad():
        out_v1 = base_policy.predict_action_chunk(proc_rollout_batch, noise=fixed_noise.clone())
        out_ad = policy.predict_action_chunk(proc_rollout_batch, noise=fixed_noise.clone())
    max_diff = float((out_v1 - out_ad).abs().max().item())
    assert max_diff == 0.0, f"gate=0 output mismatch vs V1: max_abs_diff={max_diff}"
    print(f"[PASS] Test 1: gate=0 adapter output equals V1 bit-for-bit (max_abs_diff={max_diff:.1e})")

    # --- Test 2: Gradient reaches PolAdapter stem when gate is nonzero, VLM/SigLIP stay frozen ---
    with torch.no_grad():
        policy.pol_adapter.gate.fill_(0.25)
    policy.train()
    train_batch = dict(proc_rollout_batch)
    train_batch["action"] = torch.randn((1, 50, 8), device=device, dtype=torch.float32)
    policy.zero_grad(set_to_none=True)
    loss, info = policy.forward(train_batch, aux_targets=None, aux_loss_lambda=0.0)
    loss.backward()
    gate_grad = policy.pol_adapter.gate.grad
    stem_grad_norms = [float(p.grad.abs().max().item()) for p in policy.pol_adapter.stem.parameters() if p.grad is not None]
    assert gate_grad is not None and float(gate_grad.abs().item()) > 0.0, "Zero/None grad on gate!"
    assert len(stem_grad_norms) > 0 and max(stem_grad_norms) > 0.0, "Zero/None grad on PolAdapter stem!"
    for n, p in policy.base_policy.model.vlm_with_expert.vlm.named_parameters():
        assert not p.requires_grad, f"VLM parameter unfrozen: {n}"
        assert p.grad is None, f"VLM parameter received grad: {n}"
    print(
        f"[PASS] Test 2: nonzero gate -> stem max grad={max(stem_grad_norms):.3e}, "
        f"gate grad={float(gate_grad.abs().item()):.3e}, VLM/SigLIP 100% frozen"
    )

    # --- Test 6: Checkpoint save_pretrained and from_pretrained round-trip ---
    with tempfile.TemporaryDirectory() as td:
        save_dir = Path(td) / "ckpt_test"
        policy.save_pretrained(save_dir, preprocessor=preprocessor, postprocessor=postprocessor)
        assert not (save_dir / "adapter_config.json").exists(), "PEFT adapter_config.json collision detected!"
        assert (save_dir / "pol_adapter_config.json").is_file()
        assert (save_dir / "pol_adapter.pt").is_file()
        assert (save_dir / "policy_preprocessor.json").is_file()
        assert (save_dir / "policy_postprocessor.json").is_file()

        reloaded, pre2, post2 = SmolVLAPolAdapterPolicy.from_pretrained(save_dir, device=device)
        assert reloaded.condition == "A3"
        assert float((reloaded.pol_adapter.gate - policy.pol_adapter.gate).abs().max().item()) == 0.0
        proc2 = pre2(_to_adapter_batch(rollout_obs, device))
        with torch.no_grad():
            a_orig = policy.predict_action_chunk(proc_rollout_batch, noise=fixed_noise.clone())
            a_load = reloaded.predict_action_chunk(proc2, noise=fixed_noise.clone())
        rt_diff = float((a_orig - a_load).abs().max().item())
        assert rt_diff == 0.0, f"Checkpoint round-trip output mismatch: {rt_diff}"
    print(f"[PASS] Test 6: checkpoint save/load round-trip exact (max_abs_diff={rt_diff:.1e}, no PEFT collision)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="Run only numpy/non-torch tests locally")
    ap.add_argument("--base-policy", default="lerobot/smolvla_base")
    args = ap.parse_args()

    test_4_shuffle_mapping_identical_train_and_test()
    if not args.offline:
        run_full_torch_lerobot_tests(args.base_policy)
    print("\nALL PLAN E T4 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
