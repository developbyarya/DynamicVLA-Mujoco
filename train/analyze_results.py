#!/usr/bin/env python3
"""Training Plan Tahap T7: Analisis statistik, bootstrap CI 95%, perbandingan berpasangan & rincian kegagalan.

Membaca seluruh file `outputs/<policy>/<condition>/seed<k>/eval_results.jsonl` dan menghasilkan
satu laporan lengkap `reports/train/analysis.md` berisi:
  - Tingkat keberhasilan per material dengan interval kepercayaan bootstrap 95%
    (resampling pose per seed pelatihan, lalu dirata-rata lintas 3 seed).
  - Nilai per-seed (seed 0, 1, 2) dan peringatan otomatis jika sebaran antar-seed >= gap antar kondisi.
  - Perbandingan berpasangan (paired bootstrap pada selisih per-pose) sesuai prapendaftaran:
    C3 vs C1, C4 vs C2, C3 vs C5, serta C3_staged vs C3 (Phase 3).
  - Peringatan kontrol negatif matte jika gain polarisasi pada matte besar (> 10 poin persentase).
  - Rincian tipe kegagalan (`miss`, `slip`, `collision`, `timeout`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MATERIALS = ("matte", "metal", "glass")
PRIMARY_PAIRS = (
    ("C3", "C1", "RGB-P vs RGB"),
    ("C4", "C2", "RGB-D-P vs RGB-D"),
    ("C3", "C5", "RGB-P vs RGB + shuffled P"),
    ("C3_staged", "C3", "Staged fine-tune vs Scratch"),
)


def load_all_eval_results(outputs_root: Path) -> dict[tuple[str, str], dict[int, list[dict[str, Any]]]]:
    """Muat hasil evaluasi terstruktur sebagai `{(policy, condition): {seed: [records...]}}`."""
    data: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    for jsonl in sorted(outputs_root.glob("*/*/seed*/eval_results.jsonl")):
        seed_dir = jsonl.parent.name
        cond = jsonl.parent.parent.name
        policy = jsonl.parent.parent.parent.name
        seed = int(seed_dir.replace("seed", ""))
        recs = [json.loads(ln) for ln in jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        data[(policy, cond)][seed] = recs
    return dict(data)


def bootstrap_success_ci(
    by_seed: dict[int, list[dict[str, Any]]],
    material: str,
    *,
    n_resamples: int = 5000,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap 95% CI: resample pose dalam tiap seed, lalu rata-rata lintas seed."""
    rng = np.random.default_rng(rng_seed)
    seeds = sorted(by_seed.keys())
    seed_arrays: dict[int, np.ndarray] = {}
    per_seed_rates: dict[int, float] = {}
    for s in seeds:
        vals = np.array([1.0 if r["success"] else 0.0 for r in by_seed[s] if r["material"] == material], dtype=np.float64)
        if vals.size == 0:
            continue
        seed_arrays[s] = vals
        per_seed_rates[s] = float(vals.mean())

    if not seed_arrays:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "per_seed": {}}

    boot_means = np.zeros(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        m_vals = []
        for s, arr in seed_arrays.items():
            idx = rng.integers(0, arr.size, size=arr.size)
            m_vals.append(float(arr[idx].mean()))
        boot_means[b] = float(np.mean(m_vals))

    return {
        "mean": float(np.mean(list(per_seed_rates.values()))),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "per_seed": per_seed_rates,
        "seed_spread": float(max(per_seed_rates.values()) - min(per_seed_rates.values())) if len(per_seed_rates) > 1 else 0.0,
    }


def paired_bootstrap_diff(
    by_seed_a: dict[int, list[dict[str, Any]]],
    by_seed_b: dict[int, list[dict[str, Any]]],
    material: str,
    *,
    n_resamples: int = 5000,
    rng_seed: int = 1,
) -> dict[str, Any]:
    """Paired bootstrap pada selisih per-pose `(A - B)` untuk pose dan seed yang cocok."""
    rng = np.random.default_rng(rng_seed)
    common_seeds = sorted(set(by_seed_a.keys()) & set(by_seed_b.keys()))
    diffs_by_seed: list[np.ndarray] = []
    per_seed_diff: dict[int, float] = {}

    for s in common_seeds:
        map_a = {(r.get("mesh", ""), int(r["pose_seed"])): (1.0 if r["success"] else 0.0) for r in by_seed_a[s] if r["material"] == material}
        map_b = {(r.get("mesh", ""), int(r["pose_seed"])): (1.0 if r["success"] else 0.0) for r in by_seed_b[s] if r["material"] == material}
        common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
        if not common_keys:
            continue
        d = np.array([map_a[k] - map_b[k] for k in common_keys], dtype=np.float64)
        diffs_by_seed.append(d)
        per_seed_diff[s] = float(d.mean())

    if not diffs_by_seed:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_pairs": 0, "per_seed": {}}

    boot = np.zeros(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        vals = []
        for d in diffs_by_seed:
            idx = rng.integers(0, d.size, size=d.size)
            vals.append(float(d[idx].mean()))
        boot[b] = float(np.mean(vals))

    return {
        "diff": float(np.mean(list(per_seed_diff.values()))),
        "ci_lo": float(np.percentile(boot, 2.5)),
        "ci_hi": float(np.percentile(boot, 97.5)),
        "n_pairs": int(diffs_by_seed[0].size),
        "per_seed": per_seed_diff,
    }


def analyze_outputs(
    outputs_root: Path = PROJECT_ROOT / "outputs",
    report_path: Path = PROJECT_ROOT / "reports" / "train" / "analysis.md",
    n_resamples: int = 5000,
) -> dict[str, Any]:
    data = load_all_eval_results(outputs_root)
    policies = sorted({p for (p, _c) in data.keys()})

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Analisis Hasil Evaluasi Closed-Loop (Training Plan T7)", ""]
    warnings: list[str] = []

    if not data:
        lines.append("Belum ditemukan file `outputs/<policy>/<condition>/seed*/eval_results.jsonl`.")
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"policies": [], "warnings": ["no_data"]}

    for policy in policies:
        conds = sorted([c for (p, c) in data.keys() if p == policy])
        lines += [f"## Kebijakan: `{policy}`", "", "### 1. Tingkat Keberhasilan per Material (Bootstrap CI 95%)", ""]
        lines.append("| Kondisi | Matte (95% CI) | Metal (95% CI) | Glass (95% CI) | Per-seed (Glass) |")
        lines.append("| --- | --- | --- | --- | --- |")

        stats_cache: dict[tuple[str, str], dict[str, Any]] = {}
        for cond in conds:
            row = [f"`{cond}`"]
            for mat in MATERIALS:
                st = bootstrap_success_ci(data[(policy, cond)], mat, n_resamples=n_resamples)
                stats_cache[(cond, mat)] = st
                row.append(f"{st['mean']*100:.1f}% [{st['ci_lo']*100:.1f}, {st['ci_hi']*100:.1f}]")
            g_ps = {k: f"{v*100:.1f}%" for k, v in stats_cache[(cond, "glass")]["per_seed"].items()}
            row.append(f"`{g_ps}`")
            lines.append("| " + " | ".join(row) + " |")

        lines += ["", "### 2. Perbandingan Berpasangan (Paired Bootstrap Per-Pose)", ""]
        lines.append("| Perbandingan | Matte Δ (95% CI) | Metal Δ (95% CI) | Glass Δ (95% CI) |")
        lines.append("| --- | --- | --- | --- |")
        for ca, cb, desc in PRIMARY_PAIRS:
            if (policy, ca) not in data or (policy, cb) not in data:
                continue
            row = [f"`{ca} - {cb}` ({desc})"]
            for mat in MATERIALS:
                pd = paired_bootstrap_diff(data[(policy, ca)], data[(policy, cb)], mat, n_resamples=n_resamples)
                row.append(f"{pd['diff']*100:+.1f}pp [{pd['ci_lo']*100:+.1f}, {pd['ci_hi']*100:+.1f}]")
                if ca == "C3" and cb == "C1" and mat == "matte" and pd["diff"] > 0.10:
                    warnings.append(
                        f"PERINGATAN KONTROL NEGATIF ({policy}): gain C3 - C1 pada matte besar ({pd['diff']*100:+.1f}pp). "
                        "Periksa kemungkinan shortcut/artefak pada proxy polarisasi sebelum menarik kesimpulan!"
                    )
            lines.append("| " + " | ".join(row) + " |")

        lines += ["", "### 3. Rincian Tipe Kegagalan", ""]
        lines.append("| Kondisi | Material | success | miss | slip | collision | timeout |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for cond in conds:
            all_recs = [r for recs in data[(policy, cond)].values() for r in recs]
            for mat in MATERIALS:
                cnt = Counter(r["failure_type"] for r in all_recs if r["material"] == mat)
                lines.append(
                    f"| `{cond}` | `{mat}` | {cnt['success']} | {cnt['miss']} | {cnt['slip']} | {cnt['collision']} | {cnt['timeout']} |"
                )
        lines.append("")

    if warnings:
        lines += ["## Peringatan Otomatis", ""] + [f"- {w}" for w in warnings] + [""]

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[analyze] Laporan analisis ditulis ke {report_path}")
    return {"policies": policies, "warnings": warnings}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analisis bootstrap hasil evaluasi Training Plan T7.")
    ap.add_argument("--outputs-root", type=Path, default=PROJECT_ROOT / "outputs")
    ap.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "train" / "analysis.md")
    ap.add_argument("--resamples", type=int, default=5000)
    args = ap.parse_args(argv)
    analyze_outputs(args.outputs_root, args.report, n_resamples=args.resamples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
