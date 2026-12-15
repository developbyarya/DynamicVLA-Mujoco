"""Unit tests for Plan D (XAI & Mechanism Analysis) intervention wrappers (T2)."""
from __future__ import annotations

import unittest
import numpy as np

from polgrasp.analysis.interventions import (
    apply_intervention,
    build_fixed_shuffle_map,
    make_neutral_image,
    resolve_polar_key,
)


class TestPlanDInterventions(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(123)
        self.h, self.w = 24, 32
        self.mean = [0.12, 0.49, 0.65]
        self.std = [0.15, 0.22, 0.20]
        self.act_obs = {
            "observation.state": np.zeros(8, dtype=np.float32),
            "observation.images.wrist_rgb": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
            "observation.images.global_rgb": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
            "observation.images.polar_rgb": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
            "observation.images.polar_pol": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
        }
        self.vla_obs = {
            "observation.state": np.zeros(8, dtype=np.float32),
            "task": "pick up the object",
            "observation.images.camera1": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
            "observation.images.camera2": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
            "observation.images.camera3": rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8),
        }
        self.donor = rng.integers(0, 256, (self.h, self.w, 3), dtype=np.uint8)

    def test_fixed_shuffle_derangement_and_determinism(self) -> None:
        m1 = build_fixed_shuffle_map(50, seed=20261215)
        m2 = build_fixed_shuffle_map(50, seed=20261215)
        self.assertEqual(m1, m2)
        self.assertEqual(sorted(m1), list(range(50)))
        self.assertTrue(all(d != i for i, d in enumerate(m1)))

    def test_neutral_equals_zero_after_normalization(self) -> None:
        # Exact float32 neutral -> 0.0 after (x - mean) / std
        img_f = make_neutral_image((self.h, self.w, 3), self.mean, dtype=np.float32)
        norm_f = (img_f - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        self.assertLess(float(np.max(np.abs(norm_f))), 1e-6)

        # uint8 neutral -> within quantization bound 0.5 / (255 * min_std)
        img_u8 = make_neutral_image((self.h, self.w, 3), self.mean, dtype=np.uint8)
        norm_u8 = (img_u8.astype(np.float32) / 255.0 - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        self.assertLess(float(np.max(np.abs(norm_u8))), 0.02)

    def test_wrappers_act_on_correct_key_and_do_not_mutate_other_streams(self) -> None:
        self.assertEqual(resolve_polar_key("act"), "observation.images.polar_pol")
        self.assertEqual(resolve_polar_key("smolvla"), "observation.images.camera2")

        # ACT I1_shuffle modifies ONLY polar_pol
        orig_wrist = self.act_obs["observation.images.wrist_rgb"].copy()
        orig_pol = self.act_obs["observation.images.polar_pol"].copy()
        res_act = apply_intervention(self.act_obs, intervention="I1_shuffle", policy_family="act", donor_img=self.donor)
        self.assertTrue(np.array_equal(res_act["observation.images.polar_pol"], self.donor))
        self.assertTrue(np.array_equal(res_act["observation.images.wrist_rgb"], orig_wrist))
        self.assertTrue(np.array_equal(self.act_obs["observation.images.polar_pol"], orig_pol))

        # SmolVLA I2_neutral modifies ONLY camera2
        orig_c1 = self.vla_obs["observation.images.camera1"].copy()
        res_vla = apply_intervention(
            self.vla_obs, intervention="I2_neutral", policy_family="smolvla", train_mean=self.mean, preserve_float_neutral=True
        )
        norm_c2 = (res_vla["observation.images.camera2"] - np.array(self.mean)) / np.array(self.std)
        self.assertLess(float(np.max(np.abs(norm_c2))), 1e-6)
        self.assertTrue(np.array_equal(res_vla["observation.images.camera1"], orig_c1))

        # Context ablation modifies ONLY the explicitly specified stream
        res_ctx = apply_intervention(
            self.act_obs,
            intervention="context_shuffle",
            policy_family="act",
            target_key="observation.images.wrist_rgb",
            donor_img=self.donor,
        )
        self.assertTrue(np.array_equal(res_ctx["observation.images.wrist_rgb"], self.donor))
        self.assertTrue(np.array_equal(res_ctx["observation.images.polar_pol"], orig_pol))

    def test_i3_blur_i4_noise_and_i5_channel_split(self) -> None:
        # I3 blur reduces spatial variance
        res_blur = apply_intervention(self.act_obs, intervention="I3_blur", policy_family="act", blur_sigma_px=5.0)
        self.assertLess(
            float(res_blur["observation.images.polar_pol"].astype(np.float32).std()),
            float(self.act_obs["observation.images.polar_pol"].astype(np.float32).std()),
        )

        # I4 noise adds ~0.5 std in normalized space (checked on mid-range constant image to avoid clipping)
        mid_obs = dict(self.act_obs)
        mid_obs["observation.images.polar_pol"] = np.full((64, 64, 3), 128, dtype=np.uint8)
        res_noise = apply_intervention(
            mid_obs,
            intervention="I4_noise",
            policy_family="act",
            train_std=self.std,
            noise_std_norm=0.5,
            rng=np.random.default_rng(7),
        )
        diff_norm = (
            res_noise["observation.images.polar_pol"].astype(np.float32) / 255.0 - 128.0 / 255.0
        ) / np.array(self.std, dtype=np.float32)
        self.assertAlmostEqual(float(diff_norm.std()), 0.5, delta=0.06)

        # I5_dolp_only preserves ch0 and neutralizes ch1, ch2
        res_dolp = apply_intervention(
            self.act_obs, intervention="I5_dolp_only", policy_family="act", train_mean=self.mean
        )
        pol_d = res_dolp["observation.images.polar_pol"]
        self.assertTrue(np.array_equal(pol_d[..., 0], self.act_obs["observation.images.polar_pol"][..., 0]))
        expected_n = make_neutral_image((self.h, self.w, 3), self.mean, dtype=np.uint8)
        self.assertTrue(np.array_equal(pol_d[..., 1], expected_n[..., 1]))
        self.assertTrue(np.array_equal(pol_d[..., 2], expected_n[..., 2]))

        # I5_aolp_only neutralizes ch0 and preserves ch1, ch2
        res_aolp = apply_intervention(
            self.vla_obs, intervention="I5_aolp_only", policy_family="smolvla", train_mean=self.mean
        )
        pol_a = res_aolp["observation.images.camera2"]
        self.assertTrue(np.array_equal(pol_a[..., 0], expected_n[..., 0]))
        self.assertTrue(np.array_equal(pol_a[..., 1], self.vla_obs["observation.images.camera2"][..., 1]))
        self.assertTrue(np.array_equal(pol_a[..., 2], self.vla_obs["observation.images.camera2"][..., 2]))


if __name__ == "__main__":
    unittest.main()
