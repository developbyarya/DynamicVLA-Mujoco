#!/usr/bin/env python3
"""Export a small stratified sample of validation/demo MP4 videos (never all episodes).

Supports two modes:
  1. `--mode dataset`: Reads a few validation episodes from a recorded `LeRobotDataset`
     (`data/lerobot_pol` + `data/labels/{episodes.jsonl, splits.json}`) and exports 2x2
     multi-view MP4s (`global_rgb`, `polar_rgb`, `wrist_rgb`, `polar_pol`).
  2. `--mode rollout`: Runs a small subset (`--max-videos`, default 6) of live closed-loop
     validation rollouts in `PolSimEnv` for a trained checkpoint (ACT or Diffusion Policy)
     and exports 2x2 HUD MP4s.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from polgrasp.video import compose_rollout_frame, write_mp4_frames


def export_dataset_sample_videos(
    *,
    lerobot_dir: Path,
    labels_file: Path,
    out_dir: Path,
    splits_file: Path | None = None,
    split_name: str = "val",
    max_videos: int = 6,
) -> list[str]:
    """Export up to `max_videos` stratified 2x2 MP4 previews from a recorded LeRobotDataset."""
    from record import _import_lerobot_dataset_cls

    ep_recs = [
        json.loads(ln)
        for ln in Path(labels_file).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    allowed_seeds: set[int] | None = None
    if splits_file is not None and Path(splits_file).is_file():
        sp = json.loads(Path(splits_file).read_text(encoding="utf-8"))
        seeds_list = (sp.get("all_seeds") or {}).get(split_name)
        if seeds_list:
            allowed_seeds = set(int(s) for s in seeds_list)

    candidates = [r for r in ep_recs if (allowed_seeds is None or int(r["seed"]) in allowed_seeds)]
    if not candidates:
        candidates = ep_recs

    # Stratified pick: spread across meshes & materials (e.g. 2 meshes x 3 materials = 6 videos)
    by_mm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in candidates:
        by_mm.setdefault((str(r["mesh"]), str(r["material"])), []).append(r)

    chosen: list[dict[str, Any]] = []
    idx_round = 0
    keys = sorted(by_mm.keys())
    while len(chosen) < max_videos:
        added = False
        for k in keys:
            if idx_round < len(by_mm[k]):
                chosen.append(by_mm[k][idx_round])
                added = True
                if len(chosen) >= max_videos:
                    break
        if not added:
            break
        idx_round += 1

    cls = _import_lerobot_dataset_cls()
    chosen_ep_ids = [int(r["episode_id"]) for r in chosen]
    ds = cls(repo_id="local/polarimetric_grasp", root=Path(lerobot_dir), episodes=chosen_ep_ids)
    fps = int(getattr(ds.meta, "fps", 20))

    # Group frame indices per episode_id
    frames_by_ep: dict[int, list[int]] = {ep_i: [] for ep_i in chosen_ep_ids}
    for i in range(len(ds)):
        ep_i = int(ds.hf_dataset[i]["episode_index"])
        if ep_i in frames_by_ep:
            frames_by_ep[ep_i].append(i)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    for rec in chosen:
        ep_i = int(rec["episode_id"])
        f_idxs = frames_by_ep.get(ep_i, [])
        if not f_idxs:
            continue
        vid_frames: list[np.ndarray] = []
        for step_i, ds_i in enumerate(f_idxs):
            item = ds[ds_i]
            hdr = (
                f"demo ep={ep_i:04d} ({split_name}) | {rec['mesh']} ({rec['material']}) "
                f"seed={rec['seed']} | step={step_i:03d} | lift={float(rec.get('lifted_m', 0))*100:.1f}cm"
            )
            vid_frames.append(
                compose_rollout_frame(
                    global_rgb=item.get("observation.images.global_rgb"),
                    polar_rgb=item.get("observation.images.polar_rgb"),
                    wrist_rgb=item.get("observation.images.wrist_rgb"),
                    polar_pol=item.get("observation.images.polar_pol"),
                    header_text=hdr,
                )
            )
        fname = f"demo_{split_name}_ep{ep_i:04d}_{rec['mesh']}_{rec['material']}_seed{rec['seed']}.mp4"
        out_mp4 = write_mp4_frames(vid_frames, out_dir / fname, fps=fps)
        exported.append(str(out_mp4))
        print(f"[video] Exported {out_mp4.name} ({len(vid_frames)} frames)", flush=True)

    return exported


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export a small stratified sample of validation MP4 videos.")
    ap.add_argument("--mode", choices=["dataset", "rollout"], default="dataset")
    ap.add_argument("--lerobot-dir", type=Path, default=PROJECT_ROOT / "data/lerobot_pol")
    ap.add_argument("--labels-file", type=Path, default=PROJECT_ROOT / "data/labels/episodes.jsonl")
    ap.add_argument("--splits-file", type=Path, default=PROJECT_ROOT / "data/labels/splits.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports/planb/videos")
    ap.add_argument("--max-videos", type=int, default=6)
    # Rollout mode args
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--condition", default="S")
    ap.add_argument("--run-id", default="val_preview")
    ap.add_argument("--eval-poses-file", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "dataset":
        paths = export_dataset_sample_videos(
            lerobot_dir=args.lerobot_dir,
            labels_file=args.labels_file,
            splits_file=args.splits_file,
            split_name=args.split,
            out_dir=args.out_dir,
            max_videos=args.max_videos,
        )
        print(json.dumps({"exported_videos": paths}, indent=2))
        return 0

    if args.checkpoint is None or args.eval_poses_file is None:
        raise ValueError("--mode rollout requires --checkpoint and --eval-poses-file")

    import tempfile
    from polgrasp.eval import evaluate_run
    from polgrasp.manifest import create_planb_manifest

    # Trim eval_poses_file down to only the selected video subset so rollout mode runs ONLY max_videos rollouts!
    from polgrasp.video import select_video_sample_keys

    eval_data = json.loads(args.eval_poses_file.read_text(encoding="utf-8"))
    selected = select_video_sample_keys(eval_data, max_videos=args.max_videos)
    selected_by_mesh: dict[str, set[int]] = {}
    for m_name, pid, _mat in selected:
        selected_by_mesh.setdefault(m_name, set()).add(pid)

    mini_eval = {"median_expert_steps": eval_data.get("median_expert_steps", 90), "meshes": {}}
    for m_name, m_info in eval_data["meshes"].items():
        if m_name not in selected_by_mesh:
            continue
        mini_eval["meshes"][m_name] = {
            **m_info,
            "poses": [p for p in m_info["poses"] if int(p["pose_seed"]) in selected_by_mesh[m_name]],
        }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        mini_file = tmp_p / "mini_eval.json"
        mini_file.write_text(json.dumps(mini_eval, indent=2) + "\n", encoding="utf-8")
        mf = create_planb_manifest(
            tmp_p / "mf.json",
            seeds=(),
            include_gate=False,
            pilot_variants=[{"run_id": args.run_id, "condition": args.condition, "seed": 0}],
        )
        mf.transition(args.run_id, "training", save=False)
        mf.transition(args.run_id, "trained", save=False)
        res = evaluate_run(
            mf,
            args.run_id,
            eval_poses_file=mini_file,
            results_dir=tmp_p / "res",
            repo_root=PROJECT_ROOT,
            checkpoint_override=args.checkpoint,
            update_manifest=False,
            export_videos_dir=args.out_dir,
            max_videos=args.max_videos,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
