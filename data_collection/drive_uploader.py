"""Direct Google Drive uploader for MuJoCo data collection pipelines.

Supports two backends:
  1. ``rclone`` (recommended for headless remote GPU servers):
     Fast parallel resumable transfers (`rclone copy` / `rclone sync`), supports
     personal Google Drive & Shared Drives, incremental per-episode uploads, and
     custom `rclone.conf` paths.
  2. ``gdrive_api`` (Python Google Drive API v3):
     Uses `google-api-python-client` + `google-auth` with a Service Account JSON
     (or OAuth authorized-user JSON) and a target `--drive-folder-id`.

Can be used programmatically from `collect_lerobot.py` / `collect_rgbd.py` or as
a standalone CLI:

    python -m data_collection.drive_uploader \\
        --src data_collection/lerobot_output \\
        --dest gdrive:mujoco_datasets/lerobot_output
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_DRIVE_BACKENDS = ("auto", "rclone", "gdrive_api")
VALID_DRIVE_MODES = ("copy", "sync")
VALID_DRIVE_ARCHIVES = ("none", "tar.gz", "zip")


@dataclass(frozen=True)
class DriveUploadConfig:
    """Configuration for uploading collected dataset outputs to Google Drive."""

    enabled: bool = False
    backend: str = "auto"               # "auto" | "rclone" | "gdrive_api"
    dest: str = ""                      # rclone remote path, e.g. "gdrive:mujoco_datasets/run1"
    folder_id: str = ""                 # Google Drive folder ID (for gdrive_api backend)
    credentials: str = ""               # Optional rclone.conf path OR Google credentials JSON path
    mode: str = "copy"                  # "copy" (safe, additive) | "sync" (mirror)
    per_episode: bool = False           # Upload incrementally after each episode + final sync
    archive: str = "none"               # "none" | "tar.gz" | "zip"
    delete_local: bool = False          # Delete local output only after verified successful upload
    transfers: int = 4                  # Parallel rclone transfers
    checkers: int = 8                   # Parallel rclone checkers
    retries: int = 8                    # Number of retries on transient network/quota failure
    dry_run: bool = False               # Simulate upload without transferring files

    def resolved_backend(self) -> str:
        b = str(self.backend).strip().lower()
        if b in ("rclone", "gdrive_api"):
            return b
        if self.dest and ":" in self.dest:
            return "rclone"
        if self.folder_id:
            return "gdrive_api"
        return "rclone"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["resolved_backend"] = self.resolved_backend()
        return d


def resolve_drive_upload_config(
    yaml_cfg: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> DriveUploadConfig:
    """Merge YAML ``drive_upload`` settings with optional CLI overrides and validate."""
    y = dict(yaml_cfg or {})
    c = dict(cli_overrides or {})

    def _pick(key: str, default: Any) -> Any:
        if c.get(key) is not None:
            return c[key]
        if y.get(key) is not None:
            return y[key]
        return default

    dest = str(_pick("dest", "") or "").strip()
    folder_id = str(_pick("folder_id", "") or "").strip()
    credentials_raw = str(_pick("credentials", "") or "").strip()
    if credentials_raw:
        cred_path = Path(credentials_raw).expanduser()
        if not cred_path.is_absolute() and base_dir is not None:
            candidate = (base_dir / cred_path).resolve()
            if candidate.exists():
                cred_path = candidate
        credentials = str(cred_path)
    else:
        credentials = ""

    # Auto-enable if user explicitly passes --drive-dest or --drive-folder-id on CLI,
    # unless --no-upload-drive (enabled=False) was explicitly passed.
    if c.get("enabled") is not None:
        enabled = bool(c["enabled"])
    elif c.get("dest") or c.get("folder_id"):
        enabled = True
    else:
        enabled = bool(y.get("enabled", False))

    backend = str(_pick("backend", "auto")).strip().lower()
    if backend not in VALID_DRIVE_BACKENDS:
        raise ValueError(
            f"Invalid drive_upload.backend {backend!r}. Choose from {VALID_DRIVE_BACKENDS}."
        )

    mode = str(_pick("mode", "copy")).strip().lower()
    if mode not in VALID_DRIVE_MODES:
        raise ValueError(
            f"Invalid drive_upload.mode {mode!r}. Choose from {VALID_DRIVE_MODES}."
        )

    archive = str(_pick("archive", "none")).strip().lower()
    if archive not in VALID_DRIVE_ARCHIVES:
        raise ValueError(
            f"Invalid drive_upload.archive {archive!r}. Choose from {VALID_DRIVE_ARCHIVES}."
        )

    per_episode = bool(_pick("per_episode", False))
    delete_local = bool(_pick("delete_local", False))
    transfers = max(1, int(_pick("transfers", 4)))
    checkers = max(1, int(_pick("checkers", 8)))
    retries = max(1, int(_pick("retries", 8)))
    dry_run = bool(_pick("dry_run", False))

    cfg = DriveUploadConfig(
        enabled=enabled,
        backend=backend,
        dest=dest,
        folder_id=folder_id,
        credentials=credentials,
        mode=mode,
        per_episode=per_episode,
        archive=archive,
        delete_local=delete_local,
        transfers=transfers,
        checkers=checkers,
        retries=retries,
        dry_run=dry_run,
    )

    if cfg.enabled:
        resolved = cfg.resolved_backend()
        if resolved == "rclone":
            if not cfg.dest or ":" not in cfg.dest:
                raise ValueError(
                    "Google Drive upload with rclone requires `dest` in '<remote>:<path>' format, "
                    "e.g. --drive-dest gdrive:mujoco_datasets/lerobot_output"
                )
        elif resolved == "gdrive_api":
            if not cfg.folder_id:
                raise ValueError(
                    "Google Drive upload with gdrive_api requires `--drive-folder-id <FOLDER_ID>`."
                )
            if not cfg.credentials:
                raise ValueError(
                    "Google Drive upload with gdrive_api requires `--drive-credentials <path/to/service_account.json>`."
                )

    return cfg


def add_drive_upload_args(parser: argparse.ArgumentParser) -> None:
    """Attach consistent Google Drive upload CLI flags to an ArgumentParser."""
    grp = parser.add_argument_group("Google Drive Upload")
    grp.add_argument(
        "--upload-drive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload collected dataset directly to Google Drive (auto-enabled if --drive-dest or --drive-folder-id is set)",
    )
    grp.add_argument(
        "--drive-dest",
        type=str,
        default=None,
        help="rclone destination in '<remote>:<path>' format, e.g. 'gdrive:mujoco_datasets/run1'",
    )
    grp.add_argument(
        "--drive-backend",
        type=str,
        choices=list(VALID_DRIVE_BACKENDS),
        default=None,
        help="Upload backend: 'auto' (default), 'rclone', or 'gdrive_api'",
    )
    grp.add_argument(
        "--drive-folder-id",
        type=str,
        default=None,
        help="Target Google Drive folder ID (for --drive-backend gdrive_api)",
    )
    grp.add_argument(
        "--drive-credentials",
        type=str,
        default=None,
        help="Optional path to custom rclone.conf (rclone) or service account / OAuth JSON (gdrive_api)",
    )
    grp.add_argument(
        "--drive-mode",
        type=str,
        choices=list(VALID_DRIVE_MODES),
        default=None,
        help="Transfer mode for rclone: 'copy' (safe, additive) or 'sync' (mirror)",
    )
    grp.add_argument(
        "--drive-per-episode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Incrementally upload after each episode completes (protects against spot GPU preemption)",
    )
    grp.add_argument(
        "--drive-archive",
        type=str,
        choices=list(VALID_DRIVE_ARCHIVES),
        default=None,
        help="Pack final output into a single archive before uploading ('none', 'tar.gz', or 'zip')",
    )
    grp.add_argument(
        "--drive-delete-local",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Delete local output directory after a verified successful upload (never deletes on failure)",
    )
    grp.add_argument(
        "--drive-transfers",
        type=int,
        default=None,
        help="Number of parallel file transfers for rclone (default: 4)",
    )
    grp.add_argument(
        "--drive-dry-run",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Simulate Google Drive upload without transferring or deleting files",
    )


def extract_drive_cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Extract DriveUploadConfig override dict from parsed argparse Namespace."""
    return {
        "enabled": getattr(args, "upload_drive", None),
        "backend": getattr(args, "drive_backend", None),
        "dest": getattr(args, "drive_dest", None),
        "folder_id": getattr(args, "drive_folder_id", None),
        "credentials": getattr(args, "drive_credentials", None),
        "mode": getattr(args, "drive_mode", None),
        "per_episode": getattr(args, "drive_per_episode", None),
        "archive": getattr(args, "drive_archive", None),
        "delete_local": getattr(args, "drive_delete_local", None),
        "transfers": getattr(args, "drive_transfers", None),
        "dry_run": getattr(args, "drive_dry_run", None),
    }


def validate_drive_ready(cfg: DriveUploadConfig) -> None:
    """Fail fast before long data collection if upload tools/credentials are missing."""
    if not cfg.enabled:
        return
    backend = cfg.resolved_backend()
    if backend == "rclone":
        rclone_bin = shutil.which("rclone")
        if rclone_bin is None:
            raise RuntimeError(
                "rclone tidak ditemukan di PATH. Pasang di server via:\n"
                "  sudo apt-get install -y rclone   # atau: curl https://rclone.org/install.sh | sudo bash\n"
                "Lalu konfigurasi remote Google Drive: rclone config (atau salin ~/.config/rclone/rclone.conf)."
            )
        if cfg.credentials and not Path(cfg.credentials).is_file():
            raise FileNotFoundError(f"rclone config tidak ditemukan: {cfg.credentials}")

        remote_name = cfg.dest.split(":", 1)[0] + ":"
        cmd = [rclone_bin, "listremotes"]
        if cfg.credentials:
            cmd.extend(["--config", cfg.credentials])
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        remotes = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if res.returncode == 0 and remotes and remote_name not in remotes:
            raise RuntimeError(
                f"Remote rclone {remote_name!r} tidak ditemukan. Remote tersedia: {remotes}.\n"
                f"Jalankan `rclone config` untuk membuat remote {remote_name.rstrip(':')!r} "
                f"atau salin ~/.config/rclone/rclone.conf dari mesin lokal."
            )
        if res.returncode == 0 and not remotes:
            raise RuntimeError(
                f"Belum ada remote rclone terkonfigurasi (mencari {remote_name!r}).\n"
                "Jalankan `rclone config` untuk menautkan Google Drive atau salin ~/.config/rclone/rclone.conf."
            )
    elif backend == "gdrive_api":
        if not Path(cfg.credentials).is_file():
            raise FileNotFoundError(f"File kredensial Google Drive tidak ditemukan: {cfg.credentials}")
        try:
            import googleapiclient.discovery  # noqa: F401
            import google.oauth2.service_account  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Backend gdrive_api memerlukan google-api-python-client dan google-auth.\n"
                "Pasang via: pip install google-api-python-client google-auth"
            ) from exc


def _join_rclone_dest(base_dest: str, subdir: str | None) -> str:
    if not subdir:
        return base_dest
    clean_sub = subdir.strip("/")
    if not clean_sub:
        return base_dest
    if base_dest.endswith(":") or base_dest.endswith("/"):
        return f"{base_dest}{clean_sub}"
    return f"{base_dest}/{clean_sub}"


def build_rclone_command(
    src_path: Path,
    cfg: DriveUploadConfig,
    *,
    dest_override: str | None = None,
    mode_override: str | None = None,
) -> list[str]:
    """Construct the exact rclone command line for uploading `src_path`."""
    rclone_bin = shutil.which("rclone") or "rclone"
    dest = dest_override if dest_override is not None else cfg.dest
    mode = mode_override if mode_override is not None else cfg.mode
    if src_path.is_file() and mode == "sync":
        # rclone sync does not accept a single file destination safely in all cases; copyto/copy is safer
        mode = "copy"

    cmd = [
        rclone_bin,
        mode,
        str(src_path),
        dest,
        "--transfers", str(cfg.transfers),
        "--checkers", str(cfg.checkers),
        "--drive-chunk-size", "64M",
        "--retries", str(cfg.retries),
        "--retries-sleep", "30s",
        "--low-level-retries", "20",
        "--stats-one-line",
        "--stats", "15s",
        "--stats-log-level", "NOTICE",
    ]
    if cfg.credentials:
        cmd.extend(["--config", cfg.credentials])
    if cfg.dry_run:
        cmd.append("--dry-run")
    return cmd


def _create_archive(src_dir: Path, archive_fmt: str) -> Path:
    """Pack `src_dir` into a sibling `.tar.gz` or `.zip` archive and return its path."""
    parent = src_dir.parent
    stem = src_dir.name
    if archive_fmt == "tar.gz":
        out_path = parent / f"{stem}.tar.gz"
        with tarfile.open(out_path, "w:gz") as tf:
            tf.add(src_dir, arcname=stem)
        return out_path
    if archive_fmt == "zip":
        out_path = parent / f"{stem}.zip"
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(src_dir):
                for fn in sorted(files):
                    full = Path(root) / fn
                    arcname = str(Path(stem) / full.relative_to(src_dir))
                    zf.write(full, arcname=arcname)
        return out_path
    raise ValueError(f"Unsupported archive format: {archive_fmt!r}")


def _upload_via_gdrive_api(src_path: Path, cfg: DriveUploadConfig, subdir: str | None = None) -> dict[str, Any]:
    """Upload a file or directory tree via Google Drive API v3 (service account or OAuth JSON)."""
    from google.oauth2 import credentials as oauth_creds
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    scopes = ["https://www.googleapis.com/auth/drive.file", "https://www.googleapis.com/auth/drive"]
    cred_data = json.loads(Path(cfg.credentials).read_text(encoding="utf-8"))
    if cred_data.get("type") == "service_account":
        creds = service_account.Credentials.from_service_account_file(cfg.credentials, scopes=scopes)
    else:
        creds = oauth_creds.Credentials.from_authorized_user_file(cfg.credentials, scopes=scopes)

    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    folder_cache: dict[tuple[str, str], str] = {}

    def _ensure_folder(parent_id: str, name: str) -> str:
        key = (parent_id, name)
        if key in folder_cache:
            return folder_cache[key]
        escaped = name.replace("'", "\\'")
        query = (
            f"name='{escaped}' and '{parent_id}' in parents "
            "and mimeType='application/vnd.google-apps.folder' and trashed=false"
        )
        res = service.files().list(
            q=query,
            fields="files(id, name)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        files = res.get("files") or []
        if files:
            fid = str(files[0]["id"])
        else:
            if cfg.dry_run:
                fid = f"dryrun_{name}"
            else:
                created = service.files().create(
                    body={
                        "name": name,
                        "mimeType": "application/vnd.google-apps.folder",
                        "parents": [parent_id],
                    },
                    fields="id",
                    supportsAllDrives=True,
                ).execute()
                fid = str(created["id"])
        folder_cache[key] = fid
        return fid

    def _upload_single_file(local_file: Path, parent_id: str) -> None:
        if cfg.dry_run:
            return
        escaped = local_file.name.replace("'", "\\'")
        query = f"name='{escaped}' and '{parent_id}' in parents and trashed=false"
        res = service.files().list(
            q=query,
            fields="files(id)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        existing = res.get("files") or []
        media = MediaFileUpload(str(local_file), resumable=True, chunksize=16 * 1024 * 1024)
        if existing:
            service.files().update(
                fileId=existing[0]["id"],
                media_body=media,
                supportsAllDrives=True,
            ).execute()
        else:
            service.files().create(
                body={"name": local_file.name, "parents": [parent_id]},
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            ).execute()

    target_root_id = cfg.folder_id
    if subdir:
        for part in Path(subdir).parts:
            if part not in ("", ".", "/"):
                target_root_id = _ensure_folder(target_root_id, part)

    files_uploaded = 0
    bytes_uploaded = 0
    if src_path.is_file():
        _upload_single_file(src_path, target_root_id)
        files_uploaded = 1
        bytes_uploaded = src_path.stat().st_size
    else:
        for root, _, filenames in os.walk(src_path):
            rel = Path(root).relative_to(src_path)
            cur_parent = target_root_id
            for part in rel.parts:
                if part not in ("", "."):
                    cur_parent = _ensure_folder(cur_parent, part)
            for fn in sorted(filenames):
                fpath = Path(root) / fn
                _upload_single_file(fpath, cur_parent)
                files_uploaded += 1
                bytes_uploaded += fpath.stat().st_size

    return {
        "files_uploaded": files_uploaded,
        "bytes_uploaded": bytes_uploaded,
        "target_folder_id": target_root_id,
    }


def upload_to_drive(
    src_path: str | Path,
    cfg: DriveUploadConfig,
    *,
    subdir: str | None = None,
    allow_delete_local: bool = True,
    use_archive: bool = True,
) -> dict[str, Any]:
    """Upload a dataset directory or file to Google Drive according to `cfg`."""
    src = Path(src_path).expanduser().resolve()
    if not cfg.enabled:
        return {"uploaded": False, "reason": "disabled", "src": str(src)}
    if not src.exists():
        raise FileNotFoundError(f"Upload source does not exist: {src}")

    backend = cfg.resolved_backend()
    t0 = time.perf_counter()
    archive_path: Path | None = None
    upload_target = src

    try:
        if use_archive and cfg.archive != "none" and src.is_dir():
            print(f"[drive] Packing {src} -> {cfg.archive} ...")
            archive_path = _create_archive(src, cfg.archive)
            upload_target = archive_path

        if backend == "rclone":
            dest = _join_rclone_dest(cfg.dest, subdir)
            cmd = build_rclone_command(upload_target, cfg, dest_override=dest)
            print(f"[drive] Running: {' '.join(cmd)}")
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"rclone upload failed (exit code {proc.returncode}) for {upload_target} -> {dest}"
                )
            extra: dict[str, Any] = {"dest": dest, "command": cmd}
        elif backend == "gdrive_api":
            print(f"[drive] Uploading {upload_target} -> Google Drive folder_id={cfg.folder_id} ...")
            extra = _upload_via_gdrive_api(upload_target, cfg, subdir=subdir)
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

        deleted_local = False
        if allow_delete_local and cfg.delete_local and not cfg.dry_run:
            if src.is_dir():
                shutil.rmtree(src)
            elif src.is_file():
                src.unlink()
            deleted_local = True
            print(f"[drive] Deleted local copy after verified upload: {src}")

        elapsed = time.perf_counter() - t0
        print(f"[drive] Upload complete in {elapsed:.1f}s ({backend}).")
        return {
            "uploaded": True,
            "backend": backend,
            "src": str(src),
            "archived_as": str(archive_path) if archive_path else None,
            "dry_run": bool(cfg.dry_run),
            "deleted_local": deleted_local,
            "elapsed_seconds": float(elapsed),
            **extra,
        }
    finally:
        if archive_path is not None and archive_path.exists():
            archive_path.unlink(missing_ok=True)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Upload a MuJoCo dataset folder or file directly to Google Drive."
    )
    ap.add_argument("--src", required=True, help="Local dataset directory or file to upload")
    ap.add_argument("--subdir", default=None, help="Optional relative destination subfolder")
    add_drive_upload_args(ap)
    args = ap.parse_args(argv)

    overrides = extract_drive_cli_overrides(args)
    if overrides.get("enabled") is None:
        overrides["enabled"] = True
    cfg = resolve_drive_upload_config(cli_overrides=overrides)
    validate_drive_ready(cfg)
    result = upload_to_drive(args.src, cfg, subdir=args.subdir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
