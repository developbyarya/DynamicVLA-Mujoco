"""Plan F mandatory unit tests: PolarVLM dual-SigLIP branch, Stage 1/2 freezing, LoRA zero-init, save/load round-trip.

Run on CUDA (A100/L4):
    python tests/test_polgrasp_planf_unit.py
Run offline non-torch checks locally:
    python tests/test_polgrasp_planf_unit.py --offline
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


def test_offline_shuffle_derangement() -> None:
    s1 = build_pose_seed_shuffle_map(list(range(1000, 1080)), seed=20261222)
    s2 = build_pose_seed_shuffle_map(list(range(1000, 1080)), seed=20261222)
    assert s1 == s2 and all(k != v for k, v in s1.items())
    print("[PASS] Plan F Offline Test: per-mesh derangement deterministic & fixed-point free")


def run_full_planf_torch_tests(base_policy_path: str = "lerobot/smolvla_base") -> None:
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from polgrasp.polarvlm import POLAR_BRANCH_KEY
    from polgrasp.polarvlm.eval_polarvlm import _to_polarvlm_batch, build_polarvlm_obs_from_pol_env
    from polgrasp.polarvlm.model import (
        LoRALinear,
        PolarVLMConfig,
        SmolVLAPolarVLMPolicy,
        prepare_polar_image_for_siglip,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test 1: Exact polar preprocessing (DoLP [0,1], sin/cos [-1,1], zero padding == 0.0!)
    raw_pol = torch.full((2, 3, 240, 320), 0.75, device=device)
    pre_pol = prepare_polar_image_for_siglip(raw_pol, target_hw=(512, 512))
    assert tuple(pre_pol.shape) == (2, 3, 512, 512)
    # Top padding rows (240x320 -> 384x512, top 128 rows padded) must be EXACT 0.0 across all 3 channels!
    assert float(pre_pol[:, :, :100, :].abs().max().item()) == 0.0, "Polar pad area not exact 0.0!"
    # Active pixels: ch0 == 0.75, ch1/ch2 == 0.5
    assert abs(float(pre_pol[0, 0, -10, -10].item()) - 0.75) < 1e-4
    assert abs(float(pre_pol[0, 1, -10, -10].item()) - 0.50) < 1e-4
    print("[PASS] Plan F Test 1: polar preprocessing DoLP [0,1], sin/cos [-1,1], exact 0.0 padding")

    bp = SmolVLAPolicy.from_pretrained(base_policy_path)
    bp.config.freeze_vision_encoder = True
    bp.config.train_expert_only = True
    bp.config.train_state_proj = True
    bp.config.chunk_size = 50
    bp.config.n_action_steps = 50
    bp.config.device = str(device)
    bp.config.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    bp.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(8,))
    for ck in ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"):
        bp.config.input_features[ck] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320))

    dummy_stats = {
        "observation.state": {"mean": np.zeros(8, np.float32), "std": np.ones(8, np.float32), "min": -np.ones(8, np.float32), "max": np.ones(8, np.float32)},
        "action": {"mean": np.zeros(8, np.float32), "std": np.ones(8, np.float32), "min": -np.ones(8, np.float32), "max": np.ones(8, np.float32)},
        "observation.images.camera1": {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32), "min": np.zeros((3, 1, 1), np.float32), "max": np.ones((3, 1, 1), np.float32)},
        "observation.images.camera2": {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32), "min": np.zeros((3, 1, 1), np.float32), "max": np.ones((3, 1, 1), np.float32)},
        "observation.images.camera3": {"mean": np.full((3, 1, 1), 0.5, np.float32), "std": np.full((3, 1, 1), 0.25, np.float32), "min": np.zeros((3, 1, 1), np.float32), "max": np.ones((3, 1, 1), np.float32)},
    }
    pre, post = make_pre_post_processors(policy_cfg=bp.config, dataset_stats=dummy_stats)

    rng = np.random.default_rng(11)
    fake_obs = {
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
    proc_batch = pre(_to_polarvlm_batch(build_polarvlm_obs_from_pol_env(fake_obs, "F3"), device))
    assert POLAR_BRANCH_KEY in proc_batch

    # Test 2: F2 shared 4th camera (0 extra vision params, 256 visual tokens)
    f2_pol = SmolVLAPolarVLMPolicy(bp, PolarVLMConfig(mode="shared_4th_cam", condition="F2")).to(device)
    assert f2_pol.polar_branch is None
    with torch.no_grad():
        c_f2 = f2_pol.predict_action_chunk(proc_batch)
    assert tuple(c_f2.shape) == (1, 50, 8)
    print("[PASS] Plan F Test 2: F2 shared 4th-cam forward & inference shape (1, 50, 8)")

    # Test 3: F3 separate branch + calibrate_scale + Stage 1 freeze & grad audit
    f3_pol = SmolVLAPolarVLMPolicy(bp, PolarVLMConfig(mode="separate_branch", condition="F3", stage=1)).to(device)
    cal = f3_pol.calibrate_scale(proc_batch["observation.images.camera2"])
    assert cal > 0.0
    f3_pol.train()
    tr_b = dict(proc_batch)
    tr_b["action"] = torch.randn((1, 50, 8), device=device)
    f3_pol.zero_grad(set_to_none=True)
    loss1, _ = f3_pol.forward(tr_b)
    loss1.backward()
    assert f3_pol.polar_branch.scale.grad is not None and float(f3_pol.polar_branch.scale.grad.abs().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in f3_pol.polar_branch.vision_model.embeddings.parameters())
    for n, p in f3_pol.base_policy.model.vlm_with_expert.vlm.named_parameters():
        assert not p.requires_grad and p.grad is None, f"Frozen RGB VLM leaked grad: {n}"
    print(f"[PASS] Plan F Test 3: F3 Stage 1 grads active (cal_scale={cal:.2f}), RGB SigLIP & VLM 100% frozen")

    # Test 4: Stage 2 LoRA exact zero-init identity + freeze audit
    fixed_noise = torch.randn((1, 50, 32), device=device)
    with torch.no_grad():
        out_before_lora = f3_pol.predict_action_chunk(proc_batch, noise=fixed_noise.clone())
    f3_pol.set_stage(2)
    f3_pol.to(device)
    with torch.no_grad():
        out_after_lora = f3_pol.predict_action_chunk(proc_batch, noise=fixed_noise.clone())
    lora_init_diff = float((out_before_lora - out_after_lora).abs().max().item())
    assert lora_init_diff < 1e-5, f"Stage 2 LoRA zero-init changed output: {lora_init_diff}"
    assert all(not p.requires_grad for p in f3_pol.polar_branch.vision_model.embeddings.parameters())
    lora_mods = [m for m in f3_pol.polar_branch.vision_model.modules() if isinstance(m, LoRALinear)]
    assert len(lora_mods) == 48, f"Expected 12 layers x 4 proj = 48 LoRA modules, got {len(lora_mods)}"
    f3_pol.train()
    f3_pol.zero_grad(set_to_none=True)
    loss2, _ = f3_pol.forward(tr_b)
    loss2.backward()
    assert any(m.lora_B.grad is not None and float(m.lora_B.grad.abs().max().item()) > 0.0 for m in lora_mods)
    for n, p in f3_pol.base_policy.model.vlm_with_expert.vlm.named_parameters():
        assert not p.requires_grad and p.grad is None, f"Frozen RGB VLM leaked grad in Stage 2: {n}"
    print(f"[PASS] Plan F Test 4: Stage 2 LoRA (48 modules, init_diff={lora_init_diff:.1e}), embeddings & RGB VLM frozen")

    # Test 5: Stage 2 checkpoint save/load exact round-trip (no PEFT collision!)
    with tempfile.TemporaryDirectory() as td:
        sd = Path(td) / "f3_s2_ckpt"
        f3_pol.save_pretrained(sd, preprocessor=pre, postprocessor=post)
        assert not (sd / "adapter_config.json").exists(), "PEFT adapter_config.json collision!"
        assert (sd / "polarvlm_config.json").is_file() and (sd / "polarvlm_branch.pt").is_file()
        reloaded, pre2, post2 = SmolVLAPolarVLMPolicy.from_pretrained(sd, device=device)
        p2 = pre2(_to_polarvlm_batch(build_polarvlm_obs_from_pol_env(fake_obs, "F3"), device))
        with torch.no_grad():
            a_orig = f3_pol.predict_action_chunk(proc_batch, noise=fixed_noise.clone())
            a_load = reloaded.predict_action_chunk(p2, noise=fixed_noise.clone())
        rt_diff = float((a_orig - a_load).abs().max().item())
        assert rt_diff == 0.0, f"Plan F checkpoint round-trip mismatch: {rt_diff}"
    print(f"[PASS] Plan F Test 5: Stage 2 LoRA checkpoint round-trip exact (max_abs_diff={rt_diff:.1e})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--base-policy", default="lerobot/smolvla_base")
    args = ap.parse_args()
    test_offline_shuffle_derangement()
    if not args.offline:
        run_full_planf_torch_tests(args.base_policy)
    print("\nALL PLAN F UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
