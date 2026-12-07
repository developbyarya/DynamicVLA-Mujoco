"""Unit tests for Hugging Face Hub dataset uploader integration."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.collect_lerobot import _build_arg_parser as build_lerobot_parser
from data_collection.hf_uploader import (
    HFUploadConfig,
    detect_codebase_version,
    ensure_hf_dataset_card,
    extract_hf_cli_overrides,
    resolve_hf_upload_config,
    upload_to_hf,
)
from record import _build_arg_parser as build_record_parser


class TestHFUploader(unittest.TestCase):
    def test_disabled_by_default_and_auto_enabled_with_repo(self) -> None:
        cfg0 = resolve_hf_upload_config()
        self.assertFalse(cfg0.enabled)

        cfg1 = resolve_hf_upload_config(cli_overrides={"repo_id": "arya/polarimetric-grasp-mujoco"})
        self.assertTrue(cfg1.enabled)
        self.assertEqual(cfg1.repo_id, "arya/polarimetric-grasp-mujoco")
        self.assertTrue(cfg1.private)
        self.assertEqual(cfg1.license_id, "cc-by-nc-sa-4.0")

    def test_rejects_invalid_repo_id(self) -> None:
        with self.assertRaises(ValueError):
            resolve_hf_upload_config(cli_overrides={"enabled": True, "repo_id": "missing_slash"})

    def test_dataset_card_frontmatter_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lr_dir = Path(tmp) / "lerobot_pol"
            readme = ensure_hf_dataset_card(lr_dir)
            text1 = readme.read_text(encoding="utf-8")
            self.assertTrue(text1.startswith("---\nlicense: cc-by-nc-sa-4.0\n"))
            self.assertIn("- LeRobot", text1)

            # Calling again must not duplicate frontmatter
            ensure_hf_dataset_card(lr_dir)
            text2 = readme.read_text(encoding="utf-8")
            self.assertEqual(text1, text2)

    def test_upload_to_hf_mocked_api_and_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lr_dir = root / "lerobot_pol"
            (lr_dir / "meta").mkdir(parents=True)
            (lr_dir / "meta" / "info.json").write_text(
                json.dumps({"codebase_version": "v3.0", "fps": 20}), encoding="utf-8"
            )
            labels_dir = root / "labels"
            labels_dir.mkdir()
            (labels_dir / "splits.json").write_text("{}", encoding="utf-8")

            self.assertEqual(detect_codebase_version(lr_dir), "v3.0")

            cfg = HFUploadConfig(
                enabled=True,
                repo_id="arya/polarimetric-grasp-mujoco",
                private=True,
                include_labels=True,
                include_reports=False,
                token="hf_test_token",
            )
            fake_api = mock.MagicMock()
            fake_hf_mod = mock.MagicMock()
            fake_hf_mod.HfApi.return_value = fake_api

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}):
                res = upload_to_hf(lr_dir, cfg, labels_dir=labels_dir)

            self.assertTrue(res["uploaded"])
            self.assertEqual(res["tag"], "v3.0")
            fake_api.create_repo.assert_called_once()
            fake_api.upload_large_folder.assert_called_once()
            fake_api.upload_folder.assert_called_once()
            fake_api.create_tag.assert_called_once_with(
                repo_id="arya/polarimetric-grasp-mujoco",
                repo_type="dataset",
                tag="v3.0",
                exist_ok=True,
            )

    def test_cli_parsers_accept_hf_flags(self) -> None:
        r_args = build_record_parser().parse_args(
            ["--mode", "pilot", "--hf-repo", "arya/pol-ds", "--no-hf-private", "--hf-sidecar-repo", "arya/pol-sidecar"]
        )
        r_cfg = resolve_hf_upload_config(cli_overrides=extract_hf_cli_overrides(r_args))
        self.assertTrue(r_cfg.enabled)
        self.assertFalse(r_cfg.private)
        self.assertTrue(r_cfg.upload_sidecar)
        self.assertEqual(r_cfg.sidecar_repo_id, "arya/pol-sidecar")

        c_args = build_lerobot_parser().parse_args(["--hf-repo", "arya/conv-ds", "--hf-dry-run"])
        c_cfg = resolve_hf_upload_config(cli_overrides=extract_hf_cli_overrides(c_args))
        self.assertTrue(c_cfg.enabled)
        self.assertTrue(c_cfg.dry_run)


if __name__ == "__main__":
    unittest.main()
