"""Direct Hugging Face Hub uploader for LeRobot polarimetric datasets.

Features:
  - Ensures CC BY-NC-SA 4.0 YAML frontmatter + `LeRobot` tags in `README.md`.
  - Fail-fast auth validation (`HF_TOKEN` or cached `hf auth login`) before long runs.
  - Uploads LeRobot v3 dataset (`data/lerobot_pol/`) using `HfApi.upload_folder` /
    `upload_large_folder` (with Xet acceleration when `hf-xet` is installed).
  - Auto-reads `codebase_version` from `meta/info.json` (e.g., `v3.0`) and creates
    the matching HF Hub tag so `LeRobotDataset(repo_id)` loads it cleanly.
  - Optionally uploads `data/labels/` -> `extras/labels`, `reports/` -> `extras/reports`,
    and `data/pol_sidecar/` to a dedicated `--hf-sidecar-repo` via `upload_large_folder`.

Standalone CLI usage:
  python -m data_collection.hf_uploader \\
      --lerobot-dir data/lerobot_pol \\
      --hf-repo <username>/polarimetric-grasp-mujoco \\
      --hf-private
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HFUploadConfig:
    """Configuration for uploading LeRobot datasets directly to Hugging Face Hub."""

    enabled: bool = False
    repo_id: str = ""
    sidecar_repo_id: str = ""
    private: bool = True
    license_id: str = "cc-by-nc-sa-4.0"
    include_labels: bool = True
    include_reports: bool = True
    upload_sidecar: bool = False
    revision_tag: str = ""          # Empty = auto-detect codebase_version from meta/info.json
    token: str = ""                 # Empty = use HF_TOKEN env var or cached `hf auth login`
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("token"):
            d["token"] = "***redacted***"
        return d


def resolve_hf_upload_config(
    yaml_cfg: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> HFUploadConfig:
    """Merge YAML `hf_upload` settings with CLI overrides and validate."""
    y = dict(yaml_cfg or {})
    c = dict(cli_overrides or {})

    def _pick(key: str, default: Any) -> Any:
        if c.get(key) is not None:
            return c[key]
        if y.get(key) is not None:
            return y[key]
        return default

    repo_id = str(_pick("repo_id", "") or "").strip()
    sidecar_repo_id = str(_pick("sidecar_repo_id", "") or "").strip()
    token = str(_pick("token", "") or "").strip()

    if c.get("enabled") is not None:
        enabled = bool(c["enabled"])
    elif c.get("repo_id") or c.get("sidecar_repo_id"):
        enabled = True
    else:
        enabled = bool(y.get("enabled", False))

    upload_sidecar = bool(_pick("upload_sidecar", bool(sidecar_repo_id)))
    cfg = HFUploadConfig(
        enabled=enabled,
        repo_id=repo_id,
        sidecar_repo_id=sidecar_repo_id,
        private=bool(_pick("private", True)),
        license_id=str(_pick("license_id", "cc-by-nc-sa-4.0")).strip(),
        include_labels=bool(_pick("include_labels", True)),
        include_reports=bool(_pick("include_reports", True)),
        upload_sidecar=upload_sidecar,
        revision_tag=str(_pick("revision_tag", "") or "").strip(),
        token=token,
        dry_run=bool(_pick("dry_run", False)),
    )

    if cfg.enabled:
        if not cfg.repo_id or "/" not in cfg.repo_id:
            raise ValueError(
                "Hugging Face upload requires `--hf-repo <username>/<dataset-name>`, "
                f"got {cfg.repo_id!r}."
            )
        if cfg.sidecar_repo_id and "/" not in cfg.sidecar_repo_id:
            raise ValueError(
                "Hugging Face sidecar repo must be in `<username>/<repo-name>` format, "
                f"got {cfg.sidecar_repo_id!r}."
            )
    return cfg


def add_hf_upload_args(parser: argparse.ArgumentParser) -> None:
    """Attach consistent Hugging Face Hub upload flags to an ArgumentParser."""
    grp = parser.add_argument_group("Hugging Face Hub Upload")
    grp.add_argument(
        "--upload-hf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload LeRobot dataset directly to Hugging Face Hub (auto-enabled if --hf-repo is set)",
    )
    grp.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Target Hugging Face dataset repo ID, e.g. '<username>/polarimetric-grasp-mujoco'",
    )
    grp.add_argument(
        "--hf-sidecar-repo",
        type=str,
        default=None,
        help="Optional separate HF dataset repo for large lossless pol_sidecar/ files",
    )
    grp.add_argument(
        "--hf-private",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Create/keep the HF dataset repository private (default: True)",
    )
    grp.add_argument(
        "--hf-upload-sidecar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also upload data/pol_sidecar/ using resumable upload_large_folder",
    )
    grp.add_argument(
        "--hf-include-labels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload data/labels/ into extras/labels on the HF repo (default: True)",
    )
    grp.add_argument(
        "--hf-include-reports",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload reports/ into extras/reports on the HF repo (default: True)",
    )
    grp.add_argument(
        "--hf-tag",
        type=str,
        default=None,
        help="Optional git tag to apply on HF Hub (default: auto-detect codebase_version from meta/info.json)",
    )
    grp.add_argument(
        "--hf-dry-run",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Validate and print HF upload actions without uploading bytes",
    )


def extract_hf_cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "enabled": getattr(args, "upload_hf", None),
        "repo_id": getattr(args, "hf_repo", None),
        "sidecar_repo_id": getattr(args, "hf_sidecar_repo", None),
        "private": getattr(args, "hf_private", None),
        "upload_sidecar": getattr(args, "hf_upload_sidecar", None),
        "include_labels": getattr(args, "hf_include_labels", None),
        "include_reports": getattr(args, "hf_include_reports", None),
        "revision_tag": getattr(args, "hf_tag", None),
        "dry_run": getattr(args, "hf_dry_run", None),
    }


def _resolve_hf_token(cfg: HFUploadConfig) -> str | None:
    if cfg.token:
        return cfg.token
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok.strip()
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def validate_hf_ready(cfg: HFUploadConfig) -> None:
    """Fail fast before recording if huggingface_hub or credentials are missing."""
    if not cfg.enabled:
        return
    try:
        import huggingface_hub  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub tidak terpasang. Pasang via: pip install huggingface_hub"
        ) from exc

    if cfg.dry_run:
        return

    tok = _resolve_hf_token(cfg)
    if not tok:
        raise RuntimeError(
            "Token Hugging Face tidak ditemukan. Login dulu di server via:\n"
            "  hf auth login\n"
            "atau ekspor variabel lingkungan: export HF_TOKEN='hf_...'"
        )


def ensure_hf_dataset_card(
    lerobot_dir: Path,
    *,
    license_id: str = "cc-by-nc-sa-4.0",
    task_text: str = "pick up the object",
) -> Path:
    """Ensure `lerobot_dir/README.md` has valid YAML frontmatter with TransCG license & LeRobot tags."""
    lerobot_dir.mkdir(parents=True, exist_ok=True)
    readme = lerobot_dir / "README.md"
    frontmatter = (
        "---\n"
        f"license: {license_id}\n"
        "task_categories:\n"
        "  - robotics\n"
        "tags:\n"
        "  - LeRobot\n"
        "  - polarimetric\n"
        "  - mujoco\n"
        "---\n\n"
    )
    if readme.is_file():
        existing = readme.read_text(encoding="utf-8")
        if existing.lstrip().startswith("---\n"):
            return readme
        readme.write_text(frontmatter + existing, encoding="utf-8")
        return readme

    body = (
        "# Polarimetric Grasp MuJoCo Dataset\n\n"
        "## License\n"
        f"Derived from TransCG object meshes (**{license_id}** — non-commercial, share-alike).\n\n"
        "## Anti-Leakage Guarantees\n"
        "- `depth_clean` is excluded from LeRobot features and stored only in `pol_sidecar/` as ground truth.\n"
        f"- Generic task string for all episodes: `{task_text}` (material never leaked in task text).\n"
        "- Train/val/test splits are strictly grouped by **pose seed** (`extras/labels/splits.json`).\n"
    )
    readme.write_text(frontmatter + body, encoding="utf-8")
    return readme


def detect_codebase_version(lerobot_dir: Path) -> str:
    """Read `codebase_version` (e.g., `v3.0` or `v2.1`) from `meta/info.json` if present."""
    info_path = lerobot_dir / "meta" / "info.json"
    if not info_path.is_file():
        return ""
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        return str(info.get("codebase_version") or "").strip()
    except Exception:
        return ""


def upload_to_hf(
    lerobot_dir: str | Path,
    cfg: HFUploadConfig,
    *,
    labels_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    sidecar_dir: str | Path | None = None,
    task_text: str = "pick up the object",
) -> dict[str, Any]:
    """Upload a LeRobot dataset (plus optional labels, reports, and sidecar) to Hugging Face Hub."""
    lr_path = Path(lerobot_dir).expanduser().resolve()
    if not cfg.enabled:
        return {"uploaded": False, "reason": "disabled", "lerobot_dir": str(lr_path)}
    if not lr_path.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory tidak ditemukan: {lr_path}")

    ensure_hf_dataset_card(lr_path, license_id=cfg.license_id, task_text=task_text)
    tag = cfg.revision_tag or detect_codebase_version(lr_path)

    if cfg.dry_run:
        return {
            "uploaded": False,
            "dry_run": True,
            "repo_id": cfg.repo_id,
            "sidecar_repo_id": cfg.sidecar_repo_id or None,
            "private": cfg.private,
            "tag": tag or None,
            "lerobot_dir": str(lr_path),
        }

    from huggingface_hub import HfApi

    t0 = time.perf_counter()
    token = _resolve_hf_token(cfg)
    api = HfApi(token=token)

    print(f"[hf] Ensuring dataset repo: {cfg.repo_id} (private={cfg.private}) ...")
    api.create_repo(repo_id=cfg.repo_id, repo_type="dataset", private=cfg.private, exist_ok=True)

    print(f"[hf] Uploading LeRobot dataset {lr_path} -> hf://datasets/{cfg.repo_id} ...")
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(
            repo_id=cfg.repo_id,
            repo_type="dataset",
            folder_path=str(lr_path),
        )
    else:
        api.upload_folder(
            repo_id=cfg.repo_id,
            repo_type="dataset",
            folder_path=str(lr_path),
            path_in_repo=".",
            commit_message="Upload polarimetric LeRobot dataset",
        )

    extras_uploaded: list[str] = []
    if cfg.include_labels and labels_dir is not None and Path(labels_dir).is_dir():
        print(f"[hf] Uploading labels -> {cfg.repo_id}/extras/labels ...")
        api.upload_folder(
            repo_id=cfg.repo_id,
            repo_type="dataset",
            folder_path=str(Path(labels_dir).resolve()),
            path_in_repo="extras/labels",
            commit_message="Upload episode labels and seed splits",
        )
        extras_uploaded.append("extras/labels")

    if cfg.include_reports and reports_dir is not None and Path(reports_dir).is_dir():
        print(f"[hf] Uploading reports -> {cfg.repo_id}/extras/reports ...")
        api.upload_folder(
            repo_id=cfg.repo_id,
            repo_type="dataset",
            folder_path=str(Path(reports_dir).resolve()),
            path_in_repo="extras/reports",
            commit_message="Upload validation reports",
        )
        extras_uploaded.append("extras/reports")

    if tag:
        print(f"[hf] Tagging {cfg.repo_id} with codebase tag '{tag}' ...")
        api.create_tag(repo_id=cfg.repo_id, repo_type="dataset", tag=tag, exist_ok=True)

    sidecar_target = None
    if cfg.upload_sidecar and sidecar_dir is not None and Path(sidecar_dir).is_dir():
        sc_path = Path(sidecar_dir).resolve()
        target_repo = cfg.sidecar_repo_id or cfg.repo_id
        api.create_repo(repo_id=target_repo, repo_type="dataset", private=cfg.private, exist_ok=True)
        print(f"[hf] Uploading lossless sidecar {sc_path} -> hf://datasets/{target_repo} ...")
        if cfg.sidecar_repo_id and hasattr(api, "upload_large_folder"):
            api.upload_large_folder(
                repo_id=target_repo,
                repo_type="dataset",
                folder_path=str(sc_path),
            )
            sidecar_target = target_repo
        else:
            api.upload_folder(
                repo_id=target_repo,
                repo_type="dataset",
                folder_path=str(sc_path),
                path_in_repo="extras/pol_sidecar",
                commit_message="Upload lossless polarimetric sidecar",
            )
            sidecar_target = f"{target_repo}/extras/pol_sidecar"

    elapsed = time.perf_counter() - t0
    print(f"[hf] Upload complete in {elapsed:.1f}s -> https://huggingface.co/datasets/{cfg.repo_id}")
    return {
        "uploaded": True,
        "repo_id": cfg.repo_id,
        "url": f"https://huggingface.co/datasets/{cfg.repo_id}",
        "private": cfg.private,
        "tag": tag or None,
        "extras_uploaded": extras_uploaded,
        "sidecar_target": sidecar_target,
        "elapsed_seconds": float(elapsed),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upload LeRobot dataset directly to Hugging Face Hub.")
    ap.add_argument("--lerobot-dir", type=Path, default=Path("data/lerobot_pol"), help="Path ke folder LeRobotDataset")
    ap.add_argument("--labels-dir", type=Path, default=Path("data/labels"), help="Path ke folder labels/")
    ap.add_argument("--reports-dir", type=Path, default=Path("reports"), help="Path ke folder reports/")
    ap.add_argument("--sidecar-dir", type=Path, default=Path("data/pol_sidecar"), help="Path ke folder pol_sidecar/")
    add_hf_upload_args(ap)
    args = ap.parse_args(argv)

    overrides = extract_hf_cli_overrides(args)
    if overrides.get("enabled") is None:
        overrides["enabled"] = True
    cfg = resolve_hf_upload_config(cli_overrides=overrides)
    validate_hf_ready(cfg)
    res = upload_to_hf(
        args.lerobot_dir,
        cfg,
        labels_dir=args.labels_dir if args.labels_dir.is_dir() else None,
        reports_dir=args.reports_dir if args.reports_dir.is_dir() else None,
        sidecar_dir=args.sidecar_dir if args.sidecar_dir.is_dir() else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
