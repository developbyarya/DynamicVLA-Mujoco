"""Unit tests for Google Drive upload integration in `data_collection`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.collect_lerobot import _build_arg_parser as build_lerobot_parser
from data_collection.collect_rgbd import (
    DEFAULT_COLLECTION_CONFIG_PATH,
    build_arg_parser as build_rgbd_parser,
    build_collection_plan,
)
from data_collection.drive_uploader import (
    DriveUploadConfig,
    build_rclone_command,
    extract_drive_cli_overrides,
    resolve_drive_upload_config,
    upload_to_drive,
)


class TestDriveUploadConfig(unittest.TestCase):
    def test_disabled_by_default(self) -> None:
        cfg = resolve_drive_upload_config()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.backend, "auto")
        self.assertEqual(cfg.mode, "copy")
        self.assertEqual(cfg.archive, "none")

    def test_auto_enables_when_dest_passed_via_cli(self) -> None:
        cfg = resolve_drive_upload_config(
            yaml_cfg={"enabled": False},
            cli_overrides={"dest": "gdrive:mujoco_datasets/run1", "per_episode": True},
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.resolved_backend(), "rclone")
        self.assertEqual(cfg.dest, "gdrive:mujoco_datasets/run1")
        self.assertTrue(cfg.per_episode)

    def test_explicit_disable_overrides_dest(self) -> None:
        cfg = resolve_drive_upload_config(
            yaml_cfg={"enabled": True, "dest": "gdrive:bucket"},
            cli_overrides={"enabled": False},
        )
        self.assertFalse(cfg.enabled)

    def test_validates_missing_rclone_remote_colon(self) -> None:
        with self.assertRaises(ValueError):
            resolve_drive_upload_config(cli_overrides={"enabled": True, "dest": "no_colon_path"})

    def test_validates_gdrive_api_requires_folder_and_credentials(self) -> None:
        with self.assertRaises(ValueError):
            resolve_drive_upload_config(
                cli_overrides={"enabled": True, "backend": "gdrive_api", "folder_id": "abc123"}
            )
        cfg = resolve_drive_upload_config(
            cli_overrides={
                "enabled": True,
                "backend": "gdrive_api",
                "folder_id": "abc123",
                "credentials": "/tmp/sa.json",
            }
        )
        self.assertEqual(cfg.resolved_backend(), "gdrive_api")

    def test_build_rclone_command_and_archive_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "lerobot_out"
            ds_dir.mkdir()
            (ds_dir / "info.json").write_text('{"ok": true}\n', encoding="utf-8")

            cfg = DriveUploadConfig(
                enabled=True,
                backend="rclone",
                dest="gdrive:mujoco_datasets/test",
                mode="copy",
                archive="tar.gz",
                delete_local=True,
                transfers=6,
                dry_run=False,
            )
            cmd = build_rclone_command(ds_dir, cfg)
            self.assertEqual(cmd[1], "copy")
            self.assertIn("--transfers", cmd)
            self.assertIn("6", cmd)

            seen_cmds: list[list[str]] = []

            def _fake_run(run_cmd: list[str], check: bool = False) -> mock.Mock:
                seen_cmds.append(list(run_cmd))
                # Verify archive exists while rclone is invoked
                self.assertTrue(Path(run_cmd[2]).is_file())
                self.assertTrue(run_cmd[2].endswith(".tar.gz"))
                m = mock.Mock()
                m.returncode = 0
                return m

            with mock.patch("data_collection.drive_uploader.subprocess.run", side_effect=_fake_run):
                res = upload_to_drive(ds_dir, cfg)

            self.assertTrue(res["uploaded"])
            self.assertTrue(res["deleted_local"])
            self.assertEqual(len(seen_cmds), 1)
            # Local dataset deleted after verified upload, temporary archive cleaned up
            self.assertFalse(ds_dir.exists())
            self.assertFalse((Path(tmp) / "lerobot_out.tar.gz").exists())

    def test_delete_local_never_runs_on_upload_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "keep_me"
            ds_dir.mkdir()
            (ds_dir / "file.txt").write_text("data", encoding="utf-8")

            cfg = DriveUploadConfig(
                enabled=True,
                backend="rclone",
                dest="gdrive:mujoco_datasets/fail",
                delete_local=True,
            )
            fail_proc = mock.Mock(returncode=1)
            with mock.patch("data_collection.drive_uploader.subprocess.run", return_value=fail_proc):
                with self.assertRaises(RuntimeError):
                    upload_to_drive(ds_dir, cfg)
            # Local directory must still exist!
            self.assertTrue(ds_dir.exists())

    def test_cli_parsers_accept_drive_flags(self) -> None:
        lr_args = build_lerobot_parser().parse_args(
            [
                "--episodes", "5",
                "--drive-dest", "gdrive:mujoco/lerobot",
                "--drive-per-episode",
                "--drive-archive", "tar.gz",
                "--drive-transfers", "8",
                "--drive-dry-run",
            ]
        )
        lr_ov = extract_drive_cli_overrides(lr_args)
        lr_cfg = resolve_drive_upload_config(cli_overrides=lr_ov)
        self.assertTrue(lr_cfg.enabled)
        self.assertTrue(lr_cfg.per_episode)
        self.assertEqual(lr_cfg.archive, "tar.gz")
        self.assertEqual(lr_cfg.transfers, 8)
        self.assertTrue(lr_cfg.dry_run)

        rgbd_args = build_rgbd_parser().parse_args(
            [
                "--dry-run",
                "--drive-dest", "gdrive:mujoco/rgbd",
                "--drive-mode", "sync",
            ]
        )
        plan = build_collection_plan(
            DEFAULT_COLLECTION_CONFIG_PATH,
            cli_overrides={"drive_upload": extract_drive_cli_overrides(rgbd_args)},
        )
        self.assertTrue(plan.drive_upload.enabled)
        self.assertEqual(plan.drive_upload.dest, "gdrive:mujoco/rgbd")
        self.assertEqual(plan.drive_upload.mode, "sync")


if __name__ == "__main__":
    unittest.main()
