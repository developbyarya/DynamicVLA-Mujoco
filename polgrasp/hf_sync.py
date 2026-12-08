"""Transfer/upload production dataset from mounted Google Drive to Hugging Face Hub.

Designed to run in a CPU-only Colab notebook (`notebooks/05_upload_hf.ipynb`, 0 GPU units)
or on any server. Reuses `data_collection.hf_uploader` (CC BY-NC-SA 4.0 card, Xet-accelerated
resumable `upload_large_folder`, auto LeRobot `codebase_version` tag).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from data_collection.hf_uploader import (
    resolve_hf_upload_config,
    upload_to_hf,
    validate_hf_ready,
)
from polgrasp.data import pack_dataset_archive


def _dir_size_and_count(path: Path) -> tuple[int, int]:
    if not path.is_dir():
        return 0, 0
    total_b = 0
    count = 0
    for p in path.rglob("*"):
        if p.is_file():
            total_b += p.stat().st_size
            count += 1
    return total_b, count


def inspect_drive_prod_folder(drive_prod_dir: Path) -> dict[str, Any]:
    """Pre-flight inspection of `drive:mujoco_pol/prod` mounted in Colab."""
    root = Path(drive_prod_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Folder prod di Google Drive tidak ditemukan: {root}\n"
            "Pastikan Google Drive sudah di-mount dan T9 produksi telah selesai mengunggah ke Drive."
        )

    lerobot_dir = root / "lerobot_pol"
    labels_dir = root / "labels"
    reports_dir = root / "reports"
    sidecar_dir = root / "pol_sidecar"

    info_json = lerobot_dir / "meta" / "info.json"
    meta_info: dict[str, Any] = {}
    if info_json.is_file():
        meta_info = json.loads(info_json.read_text(encoding="utf-8"))

    lr_b, lr_n = _dir_size_and_count(lerobot_dir)
    lbl_b, lbl_n = _dir_size_and_count(labels_dir)
    rep_b, rep_n = _dir_size_and_count(reports_dir)
    sc_b, sc_n = _dir_size_and_count(sidecar_dir)

    summary = {
        "drive_prod_dir": str(root),
        "lerobot_ready": info_json.is_file(),
        "total_episodes": meta_info.get("total_episodes"),
        "total_frames": meta_info.get("total_frames"),
        "codebase_version": meta_info.get("codebase_version"),
        "lerobot_pol": {"files": lr_n, "gb": round(lr_b / (1024**3), 3)},
        "labels": {"files": lbl_n, "mb": round(lbl_b / (1024**2), 3)},
        "reports": {"files": rep_n, "mb": round(rep_b / (1024**2), 3)},
        "pol_sidecar": {"files": sc_n, "gb": round(sc_b / (1024**3), 3)},
    }
    return summary


def resolve_colab_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve HF token from explicit arg, env (`HF_TOKEN`), Colab Secrets, or cached login."""
    if explicit_token and explicit_token.strip():
        tok = explicit_token.strip()
        os.environ["HF_TOKEN"] = tok
        return tok
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get("HF_TOKEN")
        if secret and str(secret).strip():
            os.environ["HF_TOKEN"] = str(secret).strip()
            return str(secret).strip()
    except Exception:
        pass
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _stage_directory_fast(src_dir: Path, dst_dir: Path) -> Path:
    """Copy a folder from mounted Google Drive onto fast local `/content` SSD (skips existing same-size files)."""
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    copied = 0
    skipped = 0
    for src_f in src_dir.rglob("*"):
        rel = src_f.relative_to(src_dir)
        dst_f = dst_dir / rel
        if src_f.is_dir():
            dst_f.mkdir(parents=True, exist_ok=True)
            continue
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        if dst_f.is_file() and dst_f.stat().st_size == src_f.stat().st_size:
            skipped += 1
            continue
        shutil.copy2(src_f, dst_f)
        copied += 1
    print(
        f"[hf_sync] Staged {src_dir.name} -> {dst_dir} "
        f"(copied={copied}, skipped={skipped}, {time.perf_counter() - t0:.1f}s)"
    )
    return dst_dir


def sync_drive_prod_to_hf(
    *,
    drive_prod_dir: Path,
    hf_repo: str,
    hf_sidecar_repo: str | None = None,
    private: bool = True,
    upload_sidecar: bool = False,
    include_labels: bool = True,
    include_reports: bool = True,
    stage_lerobot_locally: bool = True,
    local_stage_root: Path = Path("/content/hf_stage"),
    pack_planb_archive: bool = False,
    token: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload `drive_prod_dir` (`lerobot_pol`, `labels`, `reports`, optional `pol_sidecar`) to Hugging Face Hub.

    - Streams cleanly on CPU-only Colab (0 GPU compute units).
    - Uses `upload_large_folder` (resumable across disconnects + Xet acceleration).
    - Writes a durable receipt `hf_upload_receipt.json` into `drive_prod_dir`.
    """
    root = Path(drive_prod_dir)
    preflight = inspect_drive_prod_folder(root)
    if not preflight["lerobot_ready"]:
        raise RuntimeError(
            f"`lerobot_pol/meta/info.json` belum ditemukan di {root}. "
            "Tunggu sampai upload akhir T9 ke Google Drive selesai dulu."
        )

    if upload_sidecar and not hf_sidecar_repo:
        # Sidecar is ~55 GB (600 .npz files); dedicated repo ensures resumable upload_large_folder
        hf_sidecar_repo = f"{hf_repo}-sidecar"
        print(
            f"[hf_sync] Info: upload_sidecar=True tanpa hf_sidecar_repo -> "
            f"menggunakan repo terpisah '{hf_sidecar_repo}' agar resumable via upload_large_folder."
        )

    resolved_tok = resolve_colab_hf_token(token)
    cfg = resolve_hf_upload_config(
        cli_overrides={
            "enabled": True,
            "repo_id": hf_repo,
            "sidecar_repo_id": hf_sidecar_repo or "",
            "private": private,
            "include_labels": include_labels,
            "include_reports": include_reports,
            "upload_sidecar": upload_sidecar,
            "token": resolved_tok or "",
            "dry_run": dry_run,
        }
    )
    if not dry_run:
        validate_hf_ready(cfg)

    lerobot_src = root / "lerobot_pol"
    labels_src = root / "labels"
    reports_src = root / "reports"
    sidecar_src = root / "pol_sidecar"

    # Stage lerobot_pol + labels to fast local SSD (avoids Drive FUSE latency during hashing & upload)
    if stage_lerobot_locally and not dry_run:
        lerobot_upload_path = _stage_directory_fast(lerobot_src, Path(local_stage_root) / "lerobot_pol")
        labels_upload_path = (
            _stage_directory_fast(labels_src, Path(local_stage_root) / "labels")
            if labels_src.is_dir()
            else None
        )
        reports_upload_path = (
            _stage_directory_fast(reports_src, Path(local_stage_root) / "reports")
            if reports_src.is_dir()
            else None
        )
    else:
        lerobot_upload_path = lerobot_src
        labels_upload_path = labels_src if labels_src.is_dir() else None
        reports_upload_path = reports_src if reports_src.is_dir() else None

    archive_info = None
    if pack_planb_archive and not dry_run:
        # Pack single .tar archive directly from staged local copy (or Drive) onto Drive for Plan B T1
        pack_root = Path(local_stage_root) if stage_lerobot_locally else root
        archive_out = root / "polarimetric_grasp_dataset.tar"
        print(f"[hf_sync] Packing Plan B T1 archive -> {archive_out} ...")
        archive_info = pack_dataset_archive(pack_root, archive_out, compress=False)

    upload_res = upload_to_hf(
        lerobot_upload_path,
        cfg,
        labels_dir=labels_upload_path,
        reports_dir=reports_upload_path,
        sidecar_dir=sidecar_src if (upload_sidecar and sidecar_src.is_dir()) else None,
    )

    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preflight": preflight,
        "hf_upload": upload_res,
        "planb_archive": archive_info,
    }
    if not dry_run:
        receipt_path = root / "hf_upload_receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[hf_sync] Saved upload receipt -> {receipt_path}")
    return receipt
