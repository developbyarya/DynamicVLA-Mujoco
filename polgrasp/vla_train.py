"""Plan C (SmolVLA) subprocess training launcher with quiet heartbeat & Drive auto-sync.

Follows Plan C Rules 1, 4, and 5:
  - Always invokes `lerobot-train` via subprocess (never inside the notebook kernel).
  - Never hardcodes unverified SmolVLA freeze/chunk flags; reads exact CLI flag names from
    `config/vla_train.yaml` (populated after T1 `tools/inspect_smolvla_env.py` inspects the
    installed LeRobot version).
  - Quiet filtered stdout + 120s heartbeat prevents Colab IOPub websocket floods.
  - Auto-syncs every `save_freq` checkpoint (with `training_state`) to Google Drive and
    prunes older checkpoints keeping last 2 + final.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from polgrasp.train import _resolve_lerobot_train_cmd, prune_old_checkpoints
from polgrasp.vla_data import assert_safe_vla_augmentations, build_vla_rename_map


def build_smolvla_train_cmd(
    *,
    dataset_root: Path,
    output_dir: Path,
    condition: str,
    vla_cfg: dict[str, Any],
    seed: int = 0,
    encoder: str = "frozen",
    train_episode_ids: list[int] | None = None,
    resume_checkpoint: Path | None = None,
    job_name: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> list[str]:
    """Build the exact `lerobot-train` subprocess command for Plan C SmolVLA."""
    assert_safe_vla_augmentations(vla_cfg)
    smol = dict((vla_cfg.get("policies") or {}).get("smolvla") or {})
    smol.update(overrides or {})

    cmd = _resolve_lerobot_train_cmd()
    if resume_checkpoint is not None:
        cfg_json = Path(resume_checkpoint) / "pretrained_model" / "train_config.json"
        if not cfg_json.is_file():
            cfg_json = Path(resume_checkpoint) / "train_config.json"
        cmd.extend([f"--config_path={cfg_json}", "--resume=true"])
        return cmd

    policy_path = str(smol.get("policy_path", "lerobot/smolvla_base"))
    batch_size = int(smol.get("batch_size", 32))
    steps = int(smol.get("steps", 20000))
    save_freq = int(smol.get("save_freq", 2500))
    num_workers = int(smol.get("num_workers", min(4, os.cpu_count() or 2)))
    dtype = str(smol.get("dtype", "bfloat16"))
    rename_map = build_vla_rename_map(condition)

    cmd.extend(
        [
            f"--policy.path={policy_path}",
            "--policy.push_to_hub=false",
            "--policy.device=cuda",
            f"--policy.dtype={dtype}",
            "--dataset.repo_id=local/polarimetric_grasp",
            f"--dataset.root={dataset_root}",
            f"--rename_map={json.dumps(rename_map)}",
            f"--output_dir={output_dir}",
            f"--seed={int(seed)}",
            f"--steps={steps}",
            f"--batch_size={batch_size}",
            f"--num_workers={num_workers}",
            "--save_checkpoint=true",
            f"--save_freq={save_freq}",
            "--env_eval_freq=0",
            "--log_freq=200",
            "--trackio.enable=false",
        ]
    )
    if job_name:
        cmd.append(f"--job_name={job_name}")

    # Optional verified flags populated in config/vla_train.yaml after T1 inspection
    if smol.get("chunk_size") is not None:
        cmd.append(f"--policy.chunk_size={int(smol['chunk_size'])}")
    if smol.get("n_action_steps") is not None:
        cmd.append(f"--policy.n_action_steps={int(smol['n_action_steps'])}")
    if smol.get("empty_cameras") is not None:
        cmd.append(f"--policy.empty_cameras={int(smol['empty_cameras'])}")
    if smol.get("optimizer_lr") is not None:
        cmd.append(f"--policy.optimizer_lr={float(smol['optimizer_lr'])}")

    # Encoder freeze flags (exact flag names filled in from T1 `env/smolvla_flags.md`)
    freeze_flag_name = smol.get("freeze_vision_flag")
    if freeze_flag_name:
        want_freeze = str(encoder).lower() == "frozen"
        cmd.append(f"--{freeze_flag_name}={'true' if want_freeze else 'false'}")

    extra_flags = smol.get("extra_cli_flags") or []
    for f in extra_flags:
        cmd.append(str(f))

    if train_episode_ids is not None:
        cmd.append(f"--dataset.episodes={json.dumps([int(e) for e in train_episode_ids])}")
    return cmd


def run_smolvla_subprocess_with_autosync(
    cmd: list[str],
    *,
    log_path: Path,
    output_dir: Path,
    drive_ckpt_root: str | None = None,
    keep_last_n: int = 2,
    heartbeat_secs: float = 120.0,
) -> int:
    """Launch `lerobot-train` via subprocess with quiet heartbeat and Drive checkpoint auto-sync."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    synced: set[str] = set()
    stop_evt = threading.Event()

    def _sync_worker() -> None:
        if not drive_ckpt_root:
            return
        ckpt_root = Path(output_dir) / "checkpoints"
        while not stop_evt.is_set():
            if ckpt_root.is_dir():
                for p in sorted(ckpt_root.iterdir()):
                    if not (p.is_dir() and p.name.isdigit()) or p.name in synced:
                        continue
                    if (p / "training_state" / "training_step.json").is_file():
                        dest = f"{drive_ckpt_root}/{p.name}"
                        r = subprocess.run(
                            ["rclone", "copy", str(p), dest, "--transfers", "4"],
                            capture_output=True,
                            text=True,
                        )
                        if r.returncode == 0:
                            synced.add(p.name)
                            print(f"[vla-autosync] Backed up {p.name} -> {dest}", flush=True)
                            prune_old_checkpoints(Path(output_dir), keep_last_n=keep_last_n)
            stop_evt.wait(45.0)

    t_sync = threading.Thread(target=_sync_worker, daemon=True)
    t_sync.start()

    last_hb = time.monotonic()
    with log_path.open("a", encoding="utf-8") as log_fh:
        log_fh.write(
            f"\n=== LAUNCH {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\nCMD: {' '.join(cmd)}\n"
        )
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_fh.write(line)
            log_fh.flush()
            s = line.strip()
            is_tqdm = s.startswith("Training:") and ("%|" in s or "step/s" in s or "s/step" in s)
            now = time.monotonic()
            if not is_tqdm and s:
                print(s, flush=True)
                last_hb = now
            elif is_tqdm and (now - last_hb) >= heartbeat_secs:
                print(f"[heartbeat] {s}", flush=True)
                last_hb = now
        rc = proc.wait()

    stop_evt.set()
    t_sync.join(timeout=10.0)
    if rc == 0:
        prune_old_checkpoints(Path(output_dir), keep_last_n=keep_last_n)
    return int(rc)
