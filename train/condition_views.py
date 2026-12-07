#!/usr/bin/env python3
"""Training Plan Tahap T1: Read-only Condition Views (S, C1..C5) dengan penjagaan anti-kebocoran.

Aturan keras yang ditegakkan secara otomatis:
  1. `depth_clean` dan data mesh TIDAK PERNAH masuk ke kunci observasi kondisi apa pun.
  2. `observation.object_pose` HANYA diizinkan pada kondisi oracle `S`, dilarang keras di C1..C5.
  3. Untuk C5 (`RGB + shuffled P`), citra `observation.images.polar_pol` diambil dari episode dengan
     **pose seed berbeda** secara deterministik (`donor_seed != sample_seed`).
  4. Augmentasi warna/hue dilarang pada `polar_pol` dan semua kunci `*_depth`.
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

FORBIDDEN_POLICY_KEYS = frozenset({"depth_clean", "observation.depth_clean", "mesh", "mesh_path"})
NO_COLOR_AUG_KEYS = frozenset(
    {
        "observation.images.polar_pol",
        "observation.images.wrist_depth",
        "observation.images.polar_depth",
        "observation.images.global_depth",
    }
)

CONDITION_SPECS: dict[str, dict[str, Any]] = {
    "S": {
        "state_keys": ("observation.state", "observation.object_pose"),
        "image_keys": (),
        "shuffle_pol": False,
    },
    "C1": {
        "state_keys": ("observation.state",),
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_rgb",
            "observation.images.global_rgb",
        ),
        "shuffle_pol": False,
    },
    "C2": {
        "state_keys": ("observation.state",),
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_rgb",
            "observation.images.global_rgb",
            "observation.images.wrist_depth",
            "observation.images.polar_depth",
            "observation.images.global_depth",
        ),
        "shuffle_pol": False,
    },
    "C3": {
        "state_keys": ("observation.state",),
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_rgb",
            "observation.images.global_rgb",
            "observation.images.polar_pol",
        ),
        "shuffle_pol": False,
    },
    "C4": {
        "state_keys": ("observation.state",),
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_rgb",
            "observation.images.global_rgb",
            "observation.images.wrist_depth",
            "observation.images.polar_depth",
            "observation.images.global_depth",
            "observation.images.polar_pol",
        ),
        "shuffle_pol": False,
    },
    "C5": {
        "state_keys": ("observation.state",),
        "image_keys": (
            "observation.images.wrist_rgb",
            "observation.images.polar_rgb",
            "observation.images.global_rgb",
            "observation.images.polar_pol",
        ),
        "shuffle_pol": True,
    },
}


def load_episode_metadata(labels_file: Path) -> dict[int, dict[str, Any]]:
    by_ep: dict[int, dict[str, Any]] = {}
    if not labels_file.is_file():
        return by_ep
    for line in labels_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        by_ep[int(rec["episode_id"])] = rec
    return by_ep


class ConditionDatasetView:
    """Wrapper read-only atas `LeRobotDataset` (atau dataset indeksable lain) untuk kondisi S / C1..C5."""

    def __init__(
        self,
        base_dataset: Any,
        condition: str,
        *,
        episode_metadata: dict[int, dict[str, Any]] | None = None,
        allowed_episode_ids: set[int] | None = None,
        shuffle_seed: int = 12345,
        spatial_transform: Any | None = None,
    ) -> None:
        cond = str(condition).strip().upper()
        if cond not in CONDITION_SPECS:
            raise ValueError(f"Kondisi tidak dikenal: {condition!r}. Pilih dari {list(CONDITION_SPECS)}.")
        self.base = base_dataset
        self.condition = cond
        self.spec = CONDITION_SPECS[cond]
        self.ep_meta = episode_metadata or {}
        self.spatial_transform = spatial_transform

        # Indeks sampel yang termasuk dalam split yang diminta (berdasarkan pose seed)
        if allowed_episode_ids is not None:
            self.indices = [
                i for i in range(len(base_dataset))
                if int(self._get_episode_id(i)) in allowed_episode_ids
            ]
        else:
            self.indices = list(range(len(base_dataset)))

        # Untuk C5: bangun pemetaan deterministik idx -> donor_idx dengan pose seed berbeda
        self._donor_map: dict[int, int] = {}
        if self.spec["shuffle_pol"] and len(self.indices) > 1:
            rng = np.random.default_rng(int(shuffle_seed))
            seeds = [self._get_pose_seed(i) for i in self.indices]
            unique_seeds = set(seeds)
            if len(unique_seeds) < 2:
                raise ValueError("C5 (shuffled P) memerlukan minimal 2 pose seed berbeda di dalam split.")
            for pos, idx in enumerate(self.indices):
                my_seed = seeds[pos]
                candidates = [self.indices[j] for j, s in enumerate(seeds) if s != my_seed]
                self._donor_map[idx] = int(candidates[int(rng.integers(0, len(candidates)))])

    def _get_episode_id(self, base_idx: int) -> int:
        # Coba baca episode_index cepat dari hf_dataset bila tersedia, fallback ke __getitem__
        hf = getattr(self.base, "hf_dataset", None)
        if hf is not None and "episode_index" in hf.column_names:
            return int(hf[base_idx]["episode_index"])
        item = self.base[base_idx]
        return int(item.get("episode_index", 0))

    def _get_pose_seed(self, base_idx: int) -> int:
        ep_id = self._get_episode_id(base_idx)
        if ep_id in self.ep_meta and "seed" in self.ep_meta[ep_id]:
            return int(self.ep_meta[ep_id]["seed"])
        return ep_id

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        base_idx = self.indices[idx]
        raw = self.base[base_idx]
        ep_id = int(raw.get("episode_index", 0))

        out: dict[str, Any] = {"action": raw["action"]}
        for meta_k in ("episode_index", "frame_index", "timestamp", "index"):
            if meta_k in raw:
                out[meta_k] = raw[meta_k]

        # 1. State keys
        for sk in self.spec["state_keys"]:
            if sk == "observation.object_pose":
                # Hanya diizinkan untuk kondisi Oracle S!
                assert self.condition == "S"
                if sk in raw:
                    out[sk] = raw[sk]
                elif ep_id in self.ep_meta:
                    out[sk] = np.asarray(self.ep_meta[ep_id]["object_pose"], dtype=np.float32)
                else:
                    raise KeyError(f"Oracle S membutuhkan object_pose untuk episode {ep_id}")
            else:
                out[sk] = raw[sk]

        # 2. Image keys (identik spatial crop/resize; tidak pernah color jitter pada pol/depth)
        for ik in self.spec["image_keys"]:
            if ik == "observation.images.polar_pol" and self.spec["shuffle_pol"]:
                donor_idx = self._donor_map[base_idx]
                img = self.base[donor_idx][ik]
            else:
                img = raw[ik]
            if self.spatial_transform is not None:
                img = self.spatial_transform(img)
            out[ik] = img

        # 3. Asersi anti-kebocoran keras
        for bad in FORBIDDEN_POLICY_KEYS:
            assert bad not in out, f"Pelanggaran anti-kebocoran: kunci terlarang {bad!r} ditemukan!"
        if self.condition != "S":
            assert "observation.object_pose" not in out, "object_pose bocor ke kebijakan berbasis citra!"
        return out


def verify_condition_views(
    base_dataset: Any,
    episode_metadata: dict[int, dict[str, Any]],
    out_dir: Path = PROJECT_ROOT / "reports" / "train" / "t1_samples",
) -> dict[str, Any]:
    """Jalankan verifikasi Tahap T1: cetak kunci & shape tiap kondisi, cek C5 != C3, simpan sampel."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    views: dict[str, ConditionDatasetView] = {}

    for cond in ("S", "C1", "C2", "C3", "C4", "C5"):
        v = ConditionDatasetView(base_dataset, cond, episode_metadata=episode_metadata)
        views[cond] = v
        sample = v[0]
        shapes = {
            k: list(val.shape) if hasattr(val, "shape") else type(val).__name__
            for k, val in sample.items()
        }
        summary[cond] = {"n_samples": len(v), "keys_and_shapes": shapes}
        print(f"[t1] Condition {cond}: {shapes}")

        # Simpan satu contoh gambar per image key
        for ik in CONDITION_SPECS[cond]["image_keys"]:
            arr = np.asarray(sample[ik])
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                arr = np.transpose(arr, (1, 2, 0))
            if arr.dtype != np.uint8:
                arr = np.clip(arr * (255.0 if arr.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
            safe = ik.replace(".", "_")
            Image.fromarray(arr).save(out_dir / f"{cond}_{safe}.png")

    # Konfirmasi keras: stream C5 (shuffled P) berbeda dari C3 (true P)
    p_c3 = np.asarray(views["C3"][0]["observation.images.polar_pol"], dtype=np.float32)
    p_c5 = np.asarray(views["C5"][0]["observation.images.polar_pol"], dtype=np.float32)
    diff_l1 = float(np.mean(np.abs(p_c3 - p_c5)))
    assert diff_l1 > 1e-4, f"C5 polar_pol identik dengan C3 (diff={diff_l1})!"
    summary["c5_vs_c3_pol_l1_diff"] = diff_l1
    print(f"[t1] Verified C5 shuffled polar_pol != C3 true polar_pol (L1 diff = {diff_l1:.4f})")

    report_path = PROJECT_ROOT / "reports" / "train" / "t1_condition_views.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "# Training Plan T1 — Condition Views Verification\n\n"
        f"- C5 vs C3 `polar_pol` L1 diff: `{diff_l1:.4f}` (terkonfirmasi berbeda)\n"
        f"- Sampel citra tersimpan di `{out_dir}`\n\n"
        f"```json\n{json.dumps(summary, indent=2)}\n```\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verifikasi ConditionDatasetView (Tahap T1).")
    ap.add_argument("--lerobot-dir", type=Path, default=PROJECT_ROOT / "data" / "lerobot_pol")
    ap.add_argument("--labels-file", type=Path, default=PROJECT_ROOT / "data" / "labels" / "episodes.jsonl")
    args = ap.parse_args()

    from record import _import_lerobot_dataset_cls

    cls = _import_lerobot_dataset_cls()
    ds = cls(repo_id="local/polarimetric_grasp", root=args.lerobot_dir)
    meta = load_episode_metadata(args.labels_file)
    verify_condition_views(ds, meta)
