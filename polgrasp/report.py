"""Aggregation, bootstrap CI, paired comparisons, failure breakdown, and plots (`04_report`).

Reads `results/<run_id>.jsonl` (and `manifest.json`) on Drive and produces:
  - `report/planb_final_report.md`: pooled + per-seed tables, 95% bootstrap CIs, paired
    per-pose bootstrap deltas (C3-C1, C4-C2, C5-C3), seed-spread checks, matte negative
    control and C5-vs-C3 artifact checks, failure type table, outcome reading, and deviations.
  - `report/success_by_material.png`
  - `report/paired_deltas.png`
  - `report/failure_types.png`
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from polgrasp.manifest import MAIN_CONDITIONS, Manifest
from train.analyze_results import MATERIALS, bootstrap_success_ci, paired_bootstrap_diff

PLANB_PRIMARY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("C3", "C1", "RGB-P vs RGB"),
    ("C4", "C2", "RGB-D-P vs RGB-D"),
    ("C5", "C3", "RGB + shuffled P vs RGB-P (negative control)"),
)


def load_planb_results(
    results_dir: Path,
    manifest_path: Path | None = None,
) -> tuple[dict[str, dict[int, list[dict[str, Any]]]], dict[str, dict[str, Any]]]:
    """Load `results/act_<COND>_s<SEED>.jsonl` as `{condition: {seed: [records]}}`."""
    results_dir = Path(results_dir)
    by_cond_seed: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    run_meta: dict[str, dict[str, Any]] = {}

    if manifest_path is not None and Path(manifest_path).is_file():
        mf = Manifest.load(Path(manifest_path))
        for r in mf.runs:
            run_meta[r.run_id] = r.to_dict()

    for jf in sorted(results_dir.glob("act_*.jsonl")):
        rid = jf.stem
        parts = rid.split("_")
        if len(parts) < 3 or not parts[2].startswith("s"):
            continue
        cond = parts[1]
        try:
            seed = int(parts[2][1:])
        except ValueError:
            continue
        # Skip pilot variants from main-grid aggregation
        if "pilot" in rid:
            continue
        recs = []
        for ln in jf.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            # Normalize pose_seed alias for train.analyze_results compatibility
            if "pose_seed" not in r and "pose_id" in r:
                r["pose_seed"] = r["pose_id"]
            recs.append(r)
        if recs:
            by_cond_seed[cond][seed] = recs

    return dict(by_cond_seed), run_meta


def _plot_planb_charts(
    report_dir: Path,
    stats_cache: dict[tuple[str, str], dict[str, Any]],
    pair_cache: dict[tuple[str, str, str], dict[str, Any]],
    failure_counts: dict[tuple[str, str], Counter],
    conditions: list[str],
) -> list[str]:
    saved: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return saved

    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Success rate by material & condition with 95% CI
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
    x = np.arange(len(MATERIALS))
    width = 0.75 / max(len(conditions), 1)
    for i, cond in enumerate(conditions):
        means = [stats_cache[(cond, m)]["mean"] * 100.0 for m in MATERIALS]
        lo = [max(0.0, (stats_cache[(cond, m)]["mean"] - stats_cache[(cond, m)]["ci_lo"]) * 100.0) for m in MATERIALS]
        hi = [max(0.0, (stats_cache[(cond, m)]["ci_hi"] - stats_cache[(cond, m)]["mean"]) * 100.0) for m in MATERIALS]
        ax.bar(x + (i - (len(conditions) - 1) / 2.0) * width, means, width, yerr=[lo, hi], capsize=3, label=cond)
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in MATERIALS])
    ax.set_ylabel("Closed-loop Grasp Success (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Plan B (ACT): Grasp Success by Material & Condition (95% Bootstrap CI)")
    ax.legend(ncol=min(len(conditions), 5))
    ax.grid(axis="y", alpha=0.3)
    p1 = report_dir / "success_by_material.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Paired per-pose bootstrap deltas
    avail_pairs = [p for p in PLANB_PRIMARY_PAIRS if (p[0], p[1], "glass") in pair_cache]
    if avail_pairs:
        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
        px = np.arange(len(MATERIALS))
        pw = 0.7 / len(avail_pairs)
        for i, (ca, cb, _desc) in enumerate(avail_pairs):
            diffs = [pair_cache[(ca, cb, m)]["diff"] * 100.0 for m in MATERIALS]
            lo = [max(0.0, (pair_cache[(ca, cb, m)]["diff"] - pair_cache[(ca, cb, m)]["ci_lo"]) * 100.0) for m in MATERIALS]
            hi = [max(0.0, (pair_cache[(ca, cb, m)]["ci_hi"] - pair_cache[(ca, cb, m)]["diff"]) * 100.0) for m in MATERIALS]
            ax.bar(px + (i - (len(avail_pairs) - 1) / 2.0) * pw, diffs, pw, yerr=[lo, hi], capsize=3, label=f"{ca} - {cb}")
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(px)
        ax.set_xticklabels([m.capitalize() for m in MATERIALS])
        ax.set_ylabel("Paired Success Delta (pp)")
        ax.set_title("Plan B (ACT): Paired Per-Pose Bootstrap Differences (95% CI)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        p2 = report_dir / "paired_deltas.png"
        fig.tight_layout()
        fig.savefig(p2)
        plt.close(fig)
        saved.append(p2.name)

    # 3. Failure modes on glass
    fail_keys = ("success", "miss", "slip", "collision", "timeout")
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=140)
    cx = np.arange(len(conditions))
    bottom = np.zeros(len(conditions))
    for fk in fail_keys:
        vals = []
        for cond in conditions:
            cnt = failure_counts[(cond, "glass")]
            tot = max(sum(cnt.values()), 1)
            vals.append(100.0 * cnt[fk] / tot)
        vals_arr = np.asarray(vals)
        ax.bar(cx, vals_arr, bottom=bottom, label=fk)
        bottom += vals_arr
    ax.set_xticks(cx)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("Share of Glass Rollouts (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Plan B (ACT): Outcome & Failure Mode Breakdown on Glass")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    p3 = report_dir / "failure_types.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3.name)

    return saved


def generate_planb_report(
    results_dir: Path,
    report_dir: Path,
    *,
    manifest_path: Path | None = None,
    n_resamples: int = 5000,
    deviations: list[str] | None = None,
) -> dict[str, Any]:
    """Generate the complete Plan B final report (`04_report`)."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    by_cond_seed, run_meta = load_planb_results(results_dir, manifest_path=manifest_path)

    ordered_conds = [c for c in ("S", *MAIN_CONDITIONS) if c in by_cond_seed]
    warnings: list[str] = []
    stats_cache: dict[tuple[str, str], dict[str, Any]] = {}
    pair_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    failure_counts: dict[tuple[str, str], Counter] = {}

    lines = [
        "# Plan B Final Report — Polarimetric ACT Evaluation",
        "",
        "## 1. Closed-Loop Grasp Success per Material & Condition (95% Bootstrap CI)",
        "",
        "| Condition | Matte (95% CI) | Metal (95% CI) | Glass (95% CI) | Per-Seed (Glass) | Seed Spread (Glass) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for cond in ordered_conds:
        row = [f"`{cond}`"]
        for mat in MATERIALS:
            st = bootstrap_success_ci(by_cond_seed[cond], mat, n_resamples=n_resamples)
            stats_cache[(cond, mat)] = st
            row.append(f"{st['mean']*100:.1f}% [{st['ci_lo']*100:.1f}, {st['ci_hi']*100:.1f}]")
        g_st = stats_cache[(cond, "glass")]
        ps = {f"s{k}": f"{v*100:.1f}%" for k, v in sorted(g_st["per_seed"].items())}
        row.append(f"`{ps}`")
        row.append(f"{g_st['seed_spread']*100:.1f} pp")
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 2. Paired Per-Pose Bootstrap Comparisons",
        "",
        "| Comparison | Matte Δ (95% CI) | Metal Δ (95% CI) | Glass Δ (95% CI) | Per-Seed Δ (Glass) |",
        "| --- | --- | --- | --- | --- |",
    ]

    for ca, cb, desc in PLANB_PRIMARY_PAIRS:
        if ca not in by_cond_seed or cb not in by_cond_seed:
            continue
        row = [f"`{ca} - {cb}` ({desc})"]
        for mat in MATERIALS:
            pd = paired_bootstrap_diff(by_cond_seed[ca], by_cond_seed[cb], mat, n_resamples=n_resamples)
            pair_cache[(ca, cb, mat)] = pd
            row.append(f"{pd['diff']*100:+.1f}pp [{pd['ci_lo']*100:+.1f}, {pd['ci_hi']*100:+.1f}]")

            # Check seed-to-seed spread vs condition gap
            spread_a = stats_cache[(ca, mat)]["seed_spread"]
            spread_b = stats_cache[(cb, mat)]["seed_spread"]
            if max(spread_a, spread_b) >= abs(pd["diff"]) and abs(pd["diff"]) > 1e-6 and len(pd["per_seed"]) > 1:
                warnings.append(
                    f"Seed-spread caution (`{ca} - {cb}` on `{mat}`): seed-to-seed spread "
                    f"({max(spread_a, spread_b)*100:.1f} pp) >= pooled gap ({abs(pd['diff'])*100:.1f} pp); "
                    "do not over-claim a difference."
                )

            # Negative control checks
            if ca == "C3" and cb == "C1" and mat == "matte" and pd["diff"] > 0.10:
                warnings.append(
                    f"MATTE NEGATIVE CONTROL WARNING: C3 - C1 gain on matte is {pd['diff']*100:+.1f}pp (>10pp). "
                    "Investigate possible polarization proxy shortcut before making any claim."
                )
            if ca == "C5" and cb == "C3" and mat in ("glass", "metal") and abs(pd["diff"]) < 0.03:
                c3_c1 = pair_cache.get(("C3", "C1", mat), {}).get("diff", 0.0)
                if c3_c1 > 0.05:
                    warnings.append(
                        f"SHUFFLED-P CONTROL WARNING (`{mat}`): C5 is within {abs(pd['diff'])*100:.1f}pp of C3 "
                        f"even though C3 - C1 = {c3_c1*100:+.1f}pp — gain may be extra-stream capacity, not polarization signal."
                    )

        g_pd = pair_cache[(ca, cb, "glass")]
        ps_g = {f"s{k}": f"{v*100:+.1f}pp" for k, v in sorted(g_pd["per_seed"].items())}
        row.append(f"`{ps_g}`")
        lines.append("| " + " | ".join(row) + " |")

    # GPU heterogeneity warning if runs mixed different GPUs
    gpus_used = sorted({str(m.get("train", {}).get("gpu")) for m in run_meta.values() if m.get("train", {}).get("gpu")})
    if len(gpus_used) > 1:
        warnings.append(f"Mixed GPUs across runs ({gpus_used}); batch size and steps were frozen, noted for transparency.")

    lines += [
        "",
        "## 3. Failure Type Breakdown",
        "",
        "| Condition | Material | success | miss | slip | collision | timeout |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cond in ordered_conds:
        all_recs = [r for recs in by_cond_seed[cond].values() for r in recs]
        for mat in MATERIALS:
            cnt = Counter(r["failure_type"] for r in all_recs if r["material"] == mat)
            failure_counts[(cond, mat)] = cnt
            lines.append(
                f"| `{cond}` | `{mat}` | {cnt['success']} | {cnt['miss']} | {cnt['slip']} | {cnt['collision']} | {cnt['timeout']} |"
            )

    charts = _plot_planb_charts(report_dir, stats_cache, pair_cache, failure_counts, ordered_conds)
    if charts:
        lines += ["", "## 4. Plots", ""] + [f"![{c}]({c})" for c in charts]

    if warnings:
        lines += ["", "## 5. Automated Diagnostic Warnings", ""] + [f"- {w}" for w in warnings]

    # Outcome interpretation rubric
    lines += [
        "",
        "## 6. Outcome Interpretation (Plan B Decision Rule)",
        "",
        "- **C3 > C1 on glass/metal, C3 > C5, C3 ≈ C1 on matte**: Polarization provides genuine specular/transparent geometry signal to ACT.",
        "- **C4 > C2 on glass/metal**: Polarization complements corrupted depth where RGB-D fails on glass.",
        "- **C3 ≈ C1 on glass/metal**: Polarization did not improve ACT under this setup — STOP and report (do not add physics-derived normals without user sign-off).",
        "- **C3 >> C1 on matte OR C5 ≈ C3 >> C1**: Likely proxy shortcut or extra-stream capacity artifact — investigate before claiming polarization benefit.",
        "",
        "## 7. Deviations from Plan B",
        "",
    ]
    if deviations:
        lines.extend(f"- {d}" for d in deviations)
    else:
        lines.append("- None recorded.")

    md_path = report_dir / "planb_final_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "report_md": str(md_path),
        "charts": charts,
        "conditions": ordered_conds,
        "warnings": warnings,
    }
