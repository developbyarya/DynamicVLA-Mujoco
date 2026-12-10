"""Unit tests for Update 1 (T-P3): single-coordinator manifest, dual-worker parity, artifact pull & cost guard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from polgrasp.manifest import Manifest, create_planb_manifest
from polgrasp.workers import (
    CostGuard,
    assert_safe_to_destroy_worker,
    compute_sha256,
    coordinator_assign_run,
    coordinator_sync_heartbeat,
    format_worker_comparison_table,
    pull_run_artifacts_local,
    read_worker_heartbeat,
    verify_dataset_sha256,
    write_worker_heartbeat,
)


class TestDualWorkerCoordinator(unittest.TestCase):
    def test_single_writer_heartbeat_and_same_gpu_per_seed_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mpath = td_p / "manifest.json"
            m = create_planb_manifest(mpath, seeds=(0, 1))

            # Assign C1 seed 0 to vast-4090
            coordinator_assign_run(
                m,
                "act_C1_s0",
                worker="vast-4090",
                gpu="RTX 4090",
                dataset_sha256="abc123",
                expected_dataset_sha256="abc123",
            )
            # Trying to assign C2 seed 0 to a DIFFERENT GPU/worker must fail (Rule 4)
            with self.assertRaises(ValueError):
                coordinator_assign_run(
                    m,
                    "act_C2_s0",
                    worker="colab-l4",
                    gpu="NVIDIA L4",
                    dataset_sha256="abc123",
                )
            # Assigning C1 seed 1 to colab-l4 IS allowed (different seed!)
            coordinator_assign_run(
                m,
                "act_C1_s1",
                worker="colab-l4",
                gpu="NVIDIA L4",
                dataset_sha256="abc123",
            )

            # Worker writes ONLY heartbeat.json (never manifest.json); coordinator syncs it
            run_dir = td_p / "worker_runs" / "act_C1_s0"
            hb_path = write_worker_heartbeat(
                run_dir,
                run_id="act_C1_s0",
                worker="vast-4090",
                gpu="RTX 4090",
                status="training",
                step=12500,
                total_steps=30000,
                last_ckpt="/workspace/outputs/act_C1_s0/checkpoints/012500",
            )
            hb = read_worker_heartbeat(hb_path)
            self.assertIsNotNone(hb)
            assert hb is not None
            coordinator_sync_heartbeat(m, hb, gpu_hours=1.25, cost={"unit": "usd", "amount": 0.62})

            reloaded = Manifest.load(mpath)
            r0 = reloaded.get("act_C1_s0")
            self.assertEqual(r0.worker, "vast-4090")
            self.assertEqual(r0.gpu, "RTX 4090")
            self.assertEqual(r0.train["steps_done"], 12500)
            self.assertEqual(r0.gpu_hours, 1.25)
            self.assertEqual(r0.cost, {"unit": "usd", "amount": 0.62})
            self.assertFalse(r0.artifacts_pulled)

    def test_dataset_sha256_mismatch_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "a.txt"
            f2 = Path(td) / "b.txt"
            f1.write_text("dataset-v2", encoding="utf-8")
            f2.write_text("dataset-corrupt", encoding="utf-8")
            h1 = compute_sha256(f1)
            h2 = compute_sha256(f2)
            verify_dataset_sha256(h1, h1, worker="vast-4090")
            with self.assertRaises(RuntimeError):
                verify_dataset_sha256(h1, h2, worker="vast-4090")

    def test_artifact_pull_and_vast_destroy_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m = create_planb_manifest(td_p / "manifest.json", seeds=(0,))
            coordinator_assign_run(m, "act_C1_s0", worker="vast-4090", gpu="RTX 4090", dataset_sha256="deadbeef")
            m.transition("act_C1_s0", "training")
            m.transition("act_C1_s0", "trained")

            # Must refuse destroying vast-4090 before artifacts are pulled!
            with self.assertRaises(RuntimeError):
                assert_safe_to_destroy_worker(m, "vast-4090")

            # Populate worker artifacts (plus an intermediate ckpt that must NOT be pulled)
            w_run = td_p / "vast_disk" / "act_C1_s0"
            (w_run / "final_ckpt").mkdir(parents=True)
            (w_run / "intermediate_ckpt_010000").mkdir(parents=True)
            (w_run / "final_ckpt" / "model.safetensors").write_bytes(b"weights")
            (w_run / "train.log").write_text("done", encoding="utf-8")
            (w_run / "result.jsonl").write_text("{}\n", encoding="utf-8")
            (w_run / "config.yaml").write_text("steps: 30000\n", encoding="utf-8")
            (w_run / "env.json").write_text("{}\n", encoding="utf-8")

            central = td_p / "central"
            pull_run_artifacts_local(m, "act_C1_s0", worker_run_root=w_run, central_root=central)
            self.assertTrue(m.get("act_C1_s0").artifacts_pulled)
            self.assertFalse((central / "act_C1_s0" / "intermediate_ckpt_010000").exists())
            # Now destroying vast-4090 is allowed
            assert_safe_to_destroy_worker(m, "vast-4090")

    def test_dual_meter_cost_guard_and_worker_comparison_table(self) -> None:
        cg = CostGuard(
            colab_units_balance=20.0,
            vast_usd_balance=5.0,
            daily_colab_units_cap=15.0,
            daily_vast_usd_cap=4.0,
        )
        self.assertTrue(cg.can_launch("colab-l4", 10.0)[0])
        cg.record_spend("colab-l4", 10.0, run_id="act_C1_s1")
        # Next 10-unit run exceeds daily cap of 15 units
        ok, msg = cg.can_launch("colab-l4", 10.0)
        self.assertFalse(ok)
        self.assertIn("daily cap", msg.lower())

        # Vast balance check
        ok_v, msg_v = cg.can_launch("vast-4090", 6.0)
        self.assertFalse(ok_v)
        self.assertIn("insufficient", msg_v.lower())

        tbl = format_worker_comparison_table(
            [
                {"condition": "C1", "worker": "colab-l4", "seed": 0, "success_rate": 0.30},
                {"condition": "C1", "worker": "colab-l4", "seed": 1, "success_rate": 0.32},
                {"condition": "C1", "worker": "vast-4090", "seed": 2, "success_rate": 0.45},
            ]
        )
        self.assertIn("WARNING: inter-worker gap", tbl)


if __name__ == "__main__":
    unittest.main()
