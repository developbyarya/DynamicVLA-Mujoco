"""Environment verification, setup, and session recording for Plan B (`00_setup`).

Implements the fixed setup cell and verify-items:
  - GPU name, VRAM, driver version via `nvidia-smi`.
  - Python >= 3.12 check (LeRobot requirement).
  - Driver vs PyTorch CUDA wheel check (driver < 580.65 -> recommend `cu126` wheel).
  - `MUJOCO_GL=egl` offscreen rendering check with automatic `osmesa` fallback + FPS measurement.
  - `lerobot-train --help` inspection (records exact accepted flags in `env/cli_flags.md`).
  - `modeling_act.py` vision-backbone sharing inspection.
  - Durable environment record (`env/<YYYYMMDD_HHMMSS>.json`) + `env/requirements.lock`.
  - Local extraction of the dataset archive from Drive into `/content/data`.
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any


def _run_capture(cmd: list[str], *, timeout: int = 120) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def query_gpu_info() -> dict[str, Any]:
    """Query GPU name, VRAM (MB), and NVIDIA driver version via `nvidia-smi`."""
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "gpu_name": None, "vram_mb": None, "driver_version": None}
    rc, out, err = _run_capture(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out.strip():
        return {"available": False, "error": err.strip(), "gpu_name": None, "vram_mb": None, "driver_version": None}
    first_line = out.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    name = parts[0] if len(parts) > 0 else None
    vram_mb = int(float(parts[1])) if len(parts) > 1 and parts[1] else None
    driver = parts[2] if len(parts) > 2 else None
    return {
        "available": True,
        "gpu_name": name,
        "vram_mb": vram_mb,
        "driver_version": driver,
        "raw": first_line,
    }


def resolve_torch_wheel_advice(driver_version: str | None) -> dict[str, Any]:
    """Check whether NVIDIA driver supports CUDA 13 wheels (>= 580.65) or needs cu126."""
    if not driver_version:
        return {"needs_cu126": False, "driver_tuple": None, "recommendation": "No NVIDIA driver detected."}
    m = re.match(r"(\d+)\.(\d+)", str(driver_version).strip())
    if not m:
        return {"needs_cu126": False, "driver_tuple": None, "recommendation": f"Unparsed driver {driver_version!r}"}
    drv = (int(m.group(1)), int(m.group(2)))
    if drv < (580, 65):
        return {
            "needs_cu126": True,
            "driver_tuple": list(drv),
            "recommendation": (
                f"Driver {driver_version} < 580.65 (CUDA 13 min). Install PyTorch cu126 wheel: "
                "pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision"
            ),
        }
    return {
        "needs_cu126": False,
        "driver_tuple": list(drv),
        "recommendation": f"Driver {driver_version} >= 580.65; default CUDA 13 PyTorch wheels are compatible.",
    }


def check_python_version() -> dict[str, Any]:
    ver = sys.version_info
    ok = (ver.major, ver.minor) >= (3, 12)
    return {
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "meets_lerobot_min_3_12": ok,
        "advice": None if ok else "Create a Python 3.12 env (e.g. `uv venv --python 3.12`) for LeRobot.",
    }


def ensure_nvidia_egl_icd() -> str | None:
    """Register NVIDIA hardware EGL ICD on Colab/Docker if libEGL_nvidia is present (10x+ faster MuJoCo)."""
    icd_path = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if icd_path.is_file():
        return str(icd_path)
    for lib in (
        Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
        Path("/usr/local/nvidia/lib64/libEGL_nvidia.so.0"),
        Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
    ):
        if lib.exists():
            try:
                icd_path.parent.mkdir(parents=True, exist_ok=True)
                icd_path.write_text(
                    json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(lib)}}) + "\n",
                    encoding="utf-8",
                )
                return str(lib)
            except OSError:
                return None
    return None


def verify_mujoco_gl(height: int = 240, width: int = 320, n_frames: int = 20) -> dict[str, Any]:
    """Verify headless MuJoCo rendering with `MUJOCO_GL=egl`, falling back to `osmesa`."""
    nvidia_icd = ensure_nvidia_egl_icd()
    results: dict[str, Any] = {}
    chosen_backend: str | None = None

    for backend in ("egl", "osmesa"):
        code = (
            "import os, time\n"
            f"os.environ['MUJOCO_GL'] = '{backend}'\n"
            "import mujoco\n"
            "xml = '<mujoco><worldbody><light pos=\"0 0 2\"/><geom type=\"box\" size=\".1 .1 .1\"/></worldbody></mujoco>'\n"
            "m = mujoco.MjModel.from_xml_string(xml)\n"
            "d = mujoco.MjData(m)\n"
            "mujoco.mj_forward(m, d)\n"
            f"r = mujoco.Renderer(m, height={int(height)}, width={int(width)})\n"
            "t0 = time.perf_counter()\n"
            f"for _ in range({int(n_frames)}):\n"
            "    r.update_scene(d)\n"
            "    img = r.render()\n"
            "dt = time.perf_counter() - t0\n"
            "r.close()\n"
            f"print(f'OK {{img.shape}} {{({int(n_frames)}/max(dt,1e-9)):.2f}}')\n"
        )
        rc, out, err = _run_capture([sys.executable, "-c", code], timeout=60)
        if rc == 0 and "OK " in out:
            fps_str = out.strip().splitlines()[-1].split()[-1]
            results[backend] = {"ok": True, "fps": float(fps_str)}
            if chosen_backend is None:
                chosen_backend = backend
        else:
            results[backend] = {"ok": False, "error": (err or out).strip()[-400:]}

    if chosen_backend:
        os.environ["MUJOCO_GL"] = chosen_backend
        if chosen_backend == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    slowdown = None
    if results.get("egl", {}).get("ok") and results.get("osmesa", {}).get("ok"):
        slowdown = results["egl"]["fps"] / max(results["osmesa"]["fps"], 1e-6)

    return {
        "chosen_backend": chosen_backend,
        "nvidia_egl_icd": nvidia_icd,
        "backends": results,
        "egl_vs_osmesa_speedup": slowdown,
    }


def inspect_lerobot_cli_and_act(out_md: Path | None = None) -> dict[str, Any]:
    """Read `lerobot-train --help` and `modeling_act.py` directly (never assume flags/defaults)."""
    cli_bin = shutil.which("lerobot-train")
    help_text = ""
    cli_cmd: list[str] = []
    if cli_bin:
        cli_cmd = [cli_bin, "--help"]
        rc, out, err = _run_capture(cli_cmd, timeout=60)
        help_text = out if rc == 0 else (out + "\n" + err)
    else:
        cli_cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_train", "--help"]
        rc, out, err = _run_capture(cli_cmd, timeout=60)
        help_text = out if rc == 0 else (out + "\n" + err)

    flags_found = sorted(set(re.findall(r"--[a-zA-Z0-9_.\-]+", help_text)))
    key_flags = {
        "has_resume": any("resume" in f for f in flags_found),
        "has_save_freq": any("save_freq" in f for f in flags_found),
        "has_policy_type": any("policy.type" in f or f == "--policy" for f in flags_found),
        "has_dataset_repo_id": any("dataset.repo_id" in f for f in flags_found),
        "has_dataset_root": any("dataset.root" in f for f in flags_found),
        "has_dataset_episodes": any("dataset.episodes" in f for f in flags_found),
        "has_output_dir": any("output_dir" in f for f in flags_found),
        "has_seed": any(f == "--seed" for f in flags_found),
        "has_steps": any(f == "--steps" for f in flags_found),
        "has_batch_size": any("batch_size" in f for f in flags_found),
    }

    # Inspect installed ACTConfig & modeling_act.py for vision backbone sharing
    act_info: dict[str, Any] = {"installed": False}
    try:
        from lerobot.policies.act import configuration_act, modeling_act

        cfg_defaults = configuration_act.ACTConfig()
        src = inspect.getsource(modeling_act)
        # Check whether ACT instantiates a single `self.backbone` looped over `for img in batch[...]`
        shares_backbone = ("self.backbone" in src) and ("for img in" in src or "image_features" in src)
        act_info = {
            "installed": True,
            "modeling_act_file": inspect.getfile(modeling_act),
            "shares_single_vision_backbone_across_cameras": bool(shares_backbone),
            "defaults": {
                "chunk_size": getattr(cfg_defaults, "chunk_size", None),
                "n_action_steps": getattr(cfg_defaults, "n_action_steps", None),
                "vision_backbone": getattr(cfg_defaults, "vision_backbone", None),
                "pretrained_backbone_weights": getattr(cfg_defaults, "pretrained_backbone_weights", None),
                "optimizer_lr": getattr(cfg_defaults, "optimizer_lr", None),
                "optimizer_lr_backbone": getattr(cfg_defaults, "optimizer_lr_backbone", None),
                "optimizer_weight_decay": getattr(cfg_defaults, "optimizer_weight_decay", None),
            },
        }
    except Exception as exc:
        act_info = {"installed": False, "error": str(exc)}

    # Check whether train loop restores optimizer & scheduler on resume
    resume_check: dict[str, Any] = {"checked": False}
    try:
        import lerobot.scripts.lerobot_train as lt_mod

        lt_src = inspect.getsource(lt_mod)
        restores_opt = ("load_training_state" in lt_src) or ("optimizer" in lt_src and "resume" in lt_src)
        resume_check = {
            "checked": True,
            "train_script_file": inspect.getfile(lt_mod),
            "calls_load_training_state": "load_training_state" in lt_src,
            "restores_optimizer_and_scheduler": bool(restores_opt),
        }
    except Exception as exc:
        resume_check = {"checked": False, "error": str(exc)}

    result = {
        "cli_cmd": cli_cmd,
        "key_flags": key_flags,
        "all_flags_count": len(flags_found),
        "sample_flags": flags_found[:80],
        "act_inspection": act_info,
        "resume_inspection": resume_check,
    }

    if out_md is not None:
        out_md = Path(out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            "# LeRobot CLI & ACT Inspection (`00_setup`)",
            "",
            f"- Command inspected: `{' '.join(cli_cmd)}`",
            f"- Flags detected: **{len(flags_found)}**",
            "",
            "## Key CLI Flags",
            "",
            "```json",
            json.dumps(key_flags, indent=2),
            "```",
            "",
            "## ACT Vision Backbone & Defaults (`modeling_act.py` / `configuration_act.py`)",
            "",
            "```json",
            json.dumps(act_info, indent=2),
            "```",
            "",
            "## Resume State Restoration Check",
            "",
            "```json",
            json.dumps(resume_check, indent=2),
            "```",
            "",
            "## Raw `lerobot-train --help` (excerpt)",
            "",
            "```text",
            help_text[:6000].strip(),
            "```",
            "",
        ]
        out_md.write_text("\n".join(md_lines), encoding="utf-8")

    return result


def get_git_commit(repo_dir: Path) -> str:
    rc, out, _ = _run_capture(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
    return out.strip() if rc == 0 else "unknown"


def record_environment(
    env_dir: Path,
    *,
    repo_dir: Path,
    write_requirements_lock: bool = False,
    run_gl_check: bool = True,
    inspect_lerobot: bool = True,
) -> Path:
    """Write a complete session environment record (`env/<timestamp>.json`) per Design Rule 8."""
    env_dir = Path(env_dir)
    env_dir.mkdir(parents=True, exist_ok=True)

    gpu = query_gpu_info()
    py = check_python_version()
    wheel_advice = resolve_torch_wheel_advice(gpu.get("driver_version"))
    rc_pip, pip_freeze, _ = _run_capture([sys.executable, "-m", "pip", "freeze"], timeout=60)
    packages = [ln.strip() for ln in pip_freeze.splitlines() if ln.strip()] if rc_pip == 0 else []

    if write_requirements_lock and packages:
        (env_dir / "requirements.lock").write_text("\n".join(packages) + "\n", encoding="utf-8")

    gl_info = verify_mujoco_gl() if run_gl_check else {"skipped": True}
    lr_info = (
        inspect_lerobot_cli_and_act(out_md=env_dir / "cli_flags.md")
        if inspect_lerobot
        else {"skipped": True}
    )

    record = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "os": platform.platform(),
        "git_commit": get_git_commit(repo_dir),
        "python": py,
        "gpu": gpu,
        "torch_wheel_advice": wheel_advice,
        "mujoco_gl": gl_info,
        "lerobot": lr_info,
        "pip_freeze_count": len(packages),
        "pip_freeze": packages,
    }

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    out_path = env_dir / f"{stamp}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out_path


def extract_dataset_archive(archive_path: Path, dest_dir: Path) -> Path:
    """Extract the single dataset archive from Drive onto fast local storage (`/content/data`)."""
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    marker = dest_dir / ".extracted_ok"
    if marker.is_file() and (dest_dir / "lerobot_pol" / "meta" / "info.json").is_file():
        print(f"[setup] Local dataset already extracted at {dest_dir}")
        return dest_dir

    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found on Drive: {archive_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[setup] Extracting {archive_path} -> {dest_dir} ...")
    name_low = archive_path.name.lower()
    if name_low.endswith((".tar", ".tar.gz", ".tgz", ".tar.zst")):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(path=dest_dir)
    elif name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(path=dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    marker.write_text(
        json.dumps({"source": str(archive_path), "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        + "\n",
        encoding="utf-8",
    )
    print(f"[setup] Extracted in {time.perf_counter() - t0:.1f}s -> {dest_dir}")
    return dest_dir


def run_setup_session(
    *,
    drive_root: Path,
    repo_dir: Path,
    dataset_archive: Path | None = None,
    local_data_dir: Path = Path("/content/data"),
    assets_src_dir: Path | None = None,
    write_requirements_lock: bool = False,
) -> dict[str, Any]:
    """Single entry point called by the identical Cell 1 of all five Colab notebooks."""
    repo_dir = Path(repo_dir)
    # Link/copy reduced TransCG meshes from Drive if not present in the cloned repo (needed by PolSimEnv)
    if assets_src_dir is not None and Path(assets_src_dir).is_dir():
        dst_assets = repo_dir / "assets" / "transcg_mini"
        if not dst_assets.exists():
            dst_assets.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(Path(assets_src_dir), dst_assets)
            print(f"[setup] Copied reduced TransCG meshes -> {dst_assets}")

    env_dir = Path(drive_root) / "env"
    env_json = record_environment(
        env_dir,
        repo_dir=repo_dir,
        write_requirements_lock=write_requirements_lock,
        run_gl_check=True,
        inspect_lerobot=True,
    )
    extracted = None
    if dataset_archive is not None and Path(dataset_archive).is_file():
        extracted = str(extract_dataset_archive(Path(dataset_archive), Path(local_data_dir)))

    env_data = json.loads(env_json.read_text(encoding="utf-8"))
    return {
        "env_record": str(env_json),
        "gpu": env_data.get("gpu"),
        "python": env_data.get("python"),
        "mujoco_gl": env_data.get("mujoco_gl"),
        "local_data_dir": extracted,
    }
