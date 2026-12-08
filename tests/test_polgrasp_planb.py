"""Local CPU-only unit tests for Plan B (`polgrasp/` package & thin Colab notebooks).

Covers T0 requirements (atomic manifest writes, state moves, interrupted-run reset,
done-completeness, frozen config diffing, notebook structure) plus T1 condition-view
and augmentation safety guards — zero GPU or MuJoCo needed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from polgrasp.data import (
    ConditionDatasetView,
    NO_COLOR_AUG_KEYS,
    assert_safe_augmentations,
    pack_dataset_archive,
)
from polgrasp.env_record import extract_dataset_archive, resolve_torch_wheel_advice
from polgrasp.eval import (
    REQUIRED_ROLLOUT_FIELDS,
    append_rollout_record,
    load_completed_rollout_keys,
)
from polgrasp.hf_sync import inspect_drive_prod_folder, sync_drive_prod_to_hf
from polgrasp.manifest import (
    Manifest,
    atomic_write_json,
    create_planb_manifest,
    diff_frozen_configs,
)
from polgrasp.report import generate_planb_report
from polgrasp.video import compose_rollout_frame, select_video_sample_keys, write_mp4_frames


class _FakeBaseDataset:
    """Minimal in-memory LeRobot-like dataset for CPU-only condition-view tests."""

    def __init__(self, n_seeds: int = 4) -> None:
        self.samples = []
        self.ep_meta = {}
        ep_id = 0
        for s in range(1000, 1000 + n_seeds):
            for mat in ("matte", "metal", "glass"):
                self.ep_meta[ep_id] = {
                    "episode_id": ep_id,
                    "seed": s,
                    "mesh": "2-bottle3",
                    "material": mat,
                    "object_pose": [0.01 * s, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0],
                }
                # Make polar_pol uniquely encode pose seed `s` so we can assert donor_seed != my_seed
                pol_val = np.full((8, 8, 3), fill_value=s - 1000, dtype=np.uint8)
                rgb_val = np.full((8, 8, 3), fill_value=ep_id % 255, dtype=np.uint8)
                dep_val = np.full((8, 8, 3), fill_value=42, dtype=np.uint8)
                self.samples.append(
                    {
                        "episode_index": ep_id,
                        "frame_index": 0,
                        "timestamp": 0.0,
                        "index": ep_id,
                        "action": np.zeros(8, dtype=np.float32),
                        "observation.state": np.zeros(8, dtype=np.float32),
                        "observation.images.wrist_rgb": rgb_val,
                        "observation.images.polar_rgb": rgb_val,
                        "observation.images.global_rgb": rgb_val,
                        "observation.images.wrist_depth": dep_val,
                        "observation.images.polar_depth": dep_val,
                        "observation.images.global_depth": dep_val,
                        "observation.images.polar_pol": pol_val,
                    }
                )
                ep_id += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class TestPlanBManifest(unittest.TestCase):
    def test_atomic_write_and_seed_major_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mf_path = Path(tmp) / "manifest.json"
            mf = create_planb_manifest(mf_path, seeds=(0, 1, 2), include_gate=True)

            # Verify no temp files left behind
            leftovers = list(Path(tmp).glob("*.tmp"))
            self.assertEqual(leftovers, [])
            self.assertTrue(mf_path.is_file())

            # Reload and check exact Plan B grid order: Gate -> Seed 0 (C1..C5) -> Seed 1 -> Seed 2
            reloaded = Manifest.load(mf_path)
            ids = [r.run_id for r in reloaded.runs]
            self.assertEqual(len(ids), 16)  # 1 gate + 15 main
            self.assertEqual(ids[0], "act_S_s0")
            self.assertEqual(ids[1:6], ["act_C1_s0", "act_C2_s0", "act_C3_s0", "act_C4_s0", "act_C5_s0"])
            self.assertEqual(ids[6:11], ["act_C1_s1", "act_C2_s1", "act_C3_s1", "act_C4_s1", "act_C5_s1"])
            self.assertEqual(ids[11:16], ["act_C1_s2", "act_C2_s2", "act_C3_s2", "act_C4_s2", "act_C5_s2"])

    def test_state_transitions_and_done_completeness_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mf = create_planb_manifest(root / "manifest.json", seeds=(0,), include_gate=False)

            # Illegal skip: pending -> trained or pending -> done must fail
            with self.assertRaises(ValueError):
                mf.transition("act_C1_s0", "trained")
            with self.assertRaises(ValueError):
                mf.transition("act_C1_s0", "done")
            # Failed requires a reason
            with self.assertRaises(ValueError):
                mf.transition("act_C1_s0", "failed", reason="")

            # Valid progression: pending -> training -> trained -> evaluating
            mf.transition("act_C1_s0", "training")
            mf.transition("act_C1_s0", "trained")
            mf.transition("act_C1_s0", "evaluating")

            # Cannot transition to `done` while required durable artifacts are missing
            with self.assertRaises(RuntimeError):
                mf.transition("act_C1_s0", "done", base_dir=root)

            # Populate all required artifacts & verify `done` succeeds
            cfg_f = root / "config/train.yaml"
            cfg_f.parent.mkdir(parents=True)
            cfg_f.write_text("policies: {}\n", encoding="utf-8")
            split_f = root / "data/labels/splits.json"
            split_f.parent.mkdir(parents=True)
            split_f.write_text("{}\n", encoding="utf-8")
            env_f = root / "env/20261208.json"
            env_f.parent.mkdir(parents=True)
            env_f.write_text("{}\n", encoding="utf-8")
            log_f = root / "outputs/train.log"
            log_f.parent.mkdir(parents=True)
            log_f.write_text("step=100\n", encoding="utf-8")
            ckpt_d = root / "outputs/ckpt_final"
            ckpt_d.mkdir(parents=True)
            res_f = root / "results/act_C1_s0.jsonl"
            res_f.parent.mkdir(parents=True)
            res_f.write_text("\n".join(json.dumps({"i": i}) for i in range(3)) + "\n", encoding="utf-8")

            entry = mf.get("act_C1_s0")
            entry.env = str(env_f)
            entry.split_file = str(split_f)
            entry.train["config_file"] = str(cfg_f)
            entry.train["log"] = str(log_f)
            entry.train["final_ckpt"] = str(ckpt_d)
            entry.eval["result_file"] = str(res_f)
            entry.eval["rollouts_expected"] = 3
            mf.save()

            mf.transition("act_C1_s0", "done", base_dir=root)
            self.assertEqual(Manifest.load(root / "manifest.json").get("act_C1_s0").status, "done")

    def test_interrupted_run_reset_preserves_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mf_path = Path(tmp) / "manifest.json"
            mf = create_planb_manifest(mf_path, seeds=(0,), include_gate=False)

            # Simulate disconnect mid-training on C1 and mid-evaluation on C2
            e1 = mf.get("act_C1_s0")
            e1.train["steps_done"] = 15000
            e1.train["last_ckpt"] = "/drive/outputs/act/C1/seed0/checkpoints/015000"
            mf.transition("act_C1_s0", "training")

            e2 = mf.get("act_C2_s0")
            mf.transition("act_C2_s0", "training")
            mf.transition("act_C2_s0", "trained")
            e2.eval["rollouts_done"] = 142
            e2.eval["result_file"] = "/drive/results/act_C2_s0.jsonl"
            mf.transition("act_C2_s0", "evaluating")

            # Cold reload after disconnect
            mf2 = Manifest.load(mf_path)
            res = mf2.reset_interrupted_runs(save=True)
            self.assertEqual(res["training_to_pending"], ["act_C1_s0"])
            self.assertEqual(res["evaluating_to_trained"], ["act_C2_s0"])

            # Verify progress fields survived intact
            r1 = Manifest.load(mf_path).get("act_C1_s0")
            self.assertEqual(r1.status, "pending")
            self.assertEqual(r1.train["steps_done"], 15000)
            self.assertEqual(r1.train["last_ckpt"], "/drive/outputs/act/C1/seed0/checkpoints/015000")

            r2 = Manifest.load(mf_path).get("act_C2_s0")
            self.assertEqual(r2.status, "trained")
            self.assertEqual(r2.eval["rollouts_done"], 142)
            self.assertEqual(r2.eval["result_file"], "/drive/results/act_C2_s0.jsonl")

    def test_diff_frozen_configs_catches_per_condition_tuning(self) -> None:
        base_a = {"run_id": "act_C1_s0", "condition": "C1", "seed": 0, "steps": 100000, "batch_size": 16, "optimizer_lr": 1e-5}
        base_b = {"run_id": "act_C3_s0", "condition": "C3", "seed": 0, "steps": 100000, "batch_size": 16, "optimizer_lr": 1e-5}
        self.assertEqual(diff_frozen_configs(base_a, base_b), {})

        drifted = dict(base_b, optimizer_lr=5e-5)
        diffs = diff_frozen_configs(base_a, drifted)
        self.assertIn("optimizer_lr", diffs)


class TestPlanBDataEvalReportAndNotebooks(unittest.TestCase):
    def test_c5_shuffles_pol_from_different_pose_seed_and_augmentation_guard(self) -> None:
        ds = _FakeBaseDataset(n_seeds=5)
        v_c3 = ConditionDatasetView(ds, "C3", episode_metadata=ds.ep_meta)
        v_c5 = ConditionDatasetView(ds, "C5", episode_metadata=ds.ep_meta, shuffle_seed=99)

        for idx in range(len(ds)):
            my_seed_offset = ds.ep_meta[idx]["seed"] - 1000
            pol_c3 = int(v_c3[idx]["observation.images.polar_pol"][0, 0, 0])
            pol_c5 = int(v_c5[idx]["observation.images.polar_pol"][0, 0, 0])
            self.assertEqual(pol_c3, my_seed_offset)
            self.assertNotEqual(pol_c5, my_seed_offset, "C5 MUST pull polar_pol from a DIFFERENT pose seed!")
            self.assertNotIn("observation.object_pose", v_c5[idx])

        # Oracle S receives object_pose and zero images
        v_s = ConditionDatasetView(ds, "S", episode_metadata=ds.ep_meta)
        s0 = v_s[0]
        self.assertIn("observation.object_pose", s0)
        self.assertFalse(any(k.startswith("observation.images.") for k in s0))

        # Rule 5: color jitter forbidden on polarization or depth
        for bad_k in NO_COLOR_AUG_KEYS:
            with self.assertRaises(ValueError):
                assert_safe_augmentations(["observation.images.wrist_rgb"], color_jitter_keys=[bad_k])

    def test_archive_pack_and_idempotent_extract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            data_root = tmp_p / "data"
            (data_root / "lerobot_pol" / "meta").mkdir(parents=True)
            (data_root / "lerobot_pol" / "meta" / "info.json").write_text('{"total_episodes": 6}\n', encoding="utf-8")
            (data_root / "labels").mkdir(parents=True)
            (data_root / "labels" / "splits.json").write_text('{"split_unit": "pose_seed"}\n', encoding="utf-8")

            archive = tmp_p / "drive" / "dataset.tar"
            info = pack_dataset_archive(data_root, archive, compress=False)
            self.assertTrue(archive.is_file())
            self.assertGreater(info["size_bytes"], 0)

            local_dest = tmp_p / "content_data"
            extract_dataset_archive(archive, local_dest)
            self.assertTrue((local_dest / "lerobot_pol" / "meta" / "info.json").is_file())
            self.assertTrue((local_dest / "labels" / "splits.json").is_file())
            # Second call is a fast no-op
            extract_dataset_archive(archive, local_dest)

    def test_resumable_eval_jsonl_and_truncation_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_f = Path(tmp) / "act_C3_s0.jsonl"
            rec = {
                "run_id": "act_C3_s0",
                "pose_id": 90001,
                "mesh": "2-bottle3",
                "material": "glass",
                "success": True,
                "grasp_attempt": True,
                "steps_to_success": 72,
                "failure_type": "success",
                "rollout_seed": 900013,
            }
            for f in REQUIRED_ROLLOUT_FIELDS:
                self.assertIn(f, rec)
            append_rollout_record(res_f, rec)
            # Simulate truncated partial trailing line from a sudden disconnect
            with res_f.open("a", encoding="utf-8") as fh:
                fh.write('{"run_id": "act_C3_s0", "pose_id": 90002')
            done = load_completed_rollout_keys(res_f)
            self.assertEqual(done, {("2-bottle3", 90001, "glass")})

    def test_torch_wheel_driver_advice(self) -> None:
        self.assertTrue(resolve_torch_wheel_advice("550.90.07")["needs_cu126"])
        self.assertFalse(resolve_torch_wheel_advice("580.65.01")["needs_cu126"])
        self.assertFalse(resolve_torch_wheel_advice("590.10.00")["needs_cu126"])

    def test_report_generation_with_synthetic_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_dir = root / "results"
            res_dir.mkdir()
            for cond, rates in (
                ("C1", {"matte": 0.80, "metal": 0.40, "glass": 0.20}),
                ("C3", {"matte": 0.82, "metal": 0.70, "glass": 0.75}),
                ("C5", {"matte": 0.80, "metal": 0.42, "glass": 0.22}),
            ):
                for seed in (0, 1):
                    lines = []
                    for pid in range(20):
                        for mat, p in rates.items():
                            ok = (pid / 20.0) < p
                            lines.append(
                                json.dumps(
                                    {
                                        "run_id": f"act_{cond}_s{seed}",
                                        "pose_id": 90000 + pid,
                                        "mesh": "2-bottle3",
                                        "material": mat,
                                        "success": ok,
                                        "grasp_attempt": True,
                                        "steps_to_success": 65 if ok else None,
                                        "failure_type": "success" if ok else "slip",
                                        "rollout_seed": pid,
                                    }
                                )
                            )
                    (res_dir / f"act_{cond}_s{seed}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            out = generate_planb_report(res_dir, root / "report", n_resamples=300)
            self.assertTrue(Path(out["report_md"]).is_file())
            txt = Path(out["report_md"]).read_text(encoding="utf-8")
            self.assertIn("C3 - C1", txt)
            self.assertIn("C5 - C3", txt)

    def test_five_colab_notebooks_share_identical_setup_cell(self) -> None:
        expected = [
            "00_setup.ipynb",
            "01_pilot.ipynb",
            "02_train.ipynb",
            "03_eval.ipynb",
            "04_report.ipynb",
        ]
        setup_sources: list[str] = []
        for fname in expected:
            nb_path = PROJECT_ROOT / "notebooks" / fname
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(code_cells), 2)
            setup_src = "".join(code_cells[0]["source"])
            self.assertIn("polgrasp.env_record", setup_src)
            self.assertIn("MUJOCO_GL", setup_src)
            setup_sources.append(setup_src)

        # First code cell MUST be identical across all five notebooks
        self.assertEqual(len(set(setup_sources)), 1, "Shared setup cell diverged across notebooks!")

    def test_hf_sync_preflight_dry_run_and_upload_notebook(self) -> None:
        nb_path = PROJECT_ROOT / "notebooks" / "05_upload_hf.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertNotIn("accelerator", nb["metadata"])  # CPU-only (0 GPU units)

        with tempfile.TemporaryDirectory() as tmp:
            prod = Path(tmp) / "prod"
            (prod / "lerobot_pol" / "meta").mkdir(parents=True)
            (prod / "lerobot_pol" / "meta" / "info.json").write_text(
                json.dumps({"total_episodes": 600, "total_frames": 54000, "codebase_version": "v3.0"}),
                encoding="utf-8",
            )
            (prod / "labels").mkdir(parents=True)
            (prod / "labels" / "episodes.jsonl").write_text('{"episode_id": 0}\n', encoding="utf-8")
            (prod / "reports").mkdir(parents=True)
            (prod / "reports" / "expert_stats.md").write_text("# stats\n", encoding="utf-8")

            pre = inspect_drive_prod_folder(prod)
            self.assertTrue(pre["lerobot_ready"])
            self.assertEqual(pre["total_episodes"], 600)
            self.assertEqual(pre["codebase_version"], "v3.0")

            res = sync_drive_prod_to_hf(
                drive_prod_dir=prod,
                hf_repo="tester/polarimetric-grasp-mujoco",
                upload_sidecar=True,
                dry_run=True,
            )
            self.assertTrue(res["hf_upload"]["dry_run"])
            self.assertEqual(res["hf_upload"]["repo_id"], "tester/polarimetric-grasp-mujoco")
            self.assertEqual(res["hf_upload"]["sidecar_repo_id"], "tester/polarimetric-grasp-mujoco-sidecar")
            self.assertEqual(res["hf_upload"]["tag"], "v3.0")

    def test_video_sample_selection_and_mp4_export(self) -> None:
        eval_data = {
            "meshes": {
                "2-bottle3": {"poses": [{"pose_seed": 1000 + i} for i in range(10)]},
                "38-glass5": {"poses": [{"pose_seed": 2000 + i} for i in range(10)]},
            }
        }
        sel = select_video_sample_keys(eval_data, max_videos=6)
        self.assertEqual(len(sel), 6)
        # Stratified across both meshes and all 3 materials
        self.assertEqual({m for m, _p, _mat in sel}, {"2-bottle3", "38-glass5"})
        self.assertEqual({mat for _m, _p, mat in sel}, {"matte", "metal", "glass"})

        # Compose 2x2 frame and encode a short MP4
        dummy = np.full((60, 80, 3), 128, dtype=np.uint8)
        f_2x2 = compose_rollout_frame(
            global_rgb=dummy, polar_rgb=dummy, wrist_rgb=dummy, polar_pol=dummy,
            header_text="test_run | 2-bottle3 (glass) | step=001", panel_h=60, panel_w=80,
        )
        self.assertEqual(f_2x2.shape, (26 + 120, 160, 3))
        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = write_mp4_frames([f_2x2, f_2x2, f_2x2], Path(tmp) / "sample.mp4", fps=20)
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
