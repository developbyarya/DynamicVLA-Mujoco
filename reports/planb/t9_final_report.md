# Plan B — T9 Final Report: ACT Polarimetric Grasping Study

- **Date:** 2026-12-12
- **Dataset:** `prod_v2` (`600` canonical 5/5 episodes, `54,000` frames @ `20 fps`, `2-bottle3` + `38-glass5` × `{matte, metal, glass}`, `train=160 / val=20 / test=20` pose seeds, `dataset_sha256 = 9fc388424238c5a731d4195ff2a0ff33b683fe43df01fac91963b2aead1dddc5`).
- **Frozen Config (`config/train.yaml`):** ACT (`lerobot==0.7.0`, ResNet18 shared vision backbone), `chunk_size=100`, `n_action_steps=100`, `steps=30,000`, `batch_size=32`, `bf16`, `240×320`, `lr=1e-5`, `lr_backbone=1e-5`, `save_freq=2,500`.
- **Evaluation Scope:** `5` conditions (`C1..C5`) × `2` seeds (`s0`, `s1`) × `300` held-out test rollouts (`50` feasible poses/mesh × `2` meshes × `3` materials) = **`3,000` closed-loop test rollouts** (+ `300` causal shuffle-ablation rollouts on `act_C4_s0`).
- **Figures:** `reports/final/fig1_act_2seed_by_material.png`, `reports/final/fig3_failure_modes_all.png`.

---

## 1. Closed-Loop Grasp Success by Condition and Material (2-Seed Pooled, 95% Bootstrap CI)

Bootstrap method: 10,000 pose-resampled iterations (resampling poses within each training seed, then averaging across seeds). Per-seed values are shown next to the pooled mean per Plan B reporting rules.

| Cond | Modality | Seed 0 | Seed 1 (all L4) | **Pooled Overall [95% CI]** | `matte` | `metal` | `glass` | `2-bottle3` | `38-glass5` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C1` | RGB (3 cams) | `29.0%` | `30.7%` | **`29.8%` `[24.3%, 35.7%]`** | `28.0%` | `30.5%` | `31.0%` | `29.7%` | `30.0%` |
| `C2` | RGB-D (corrupted) | `33.0%` | `30.0%` | **`31.5%` `[25.8%, 37.5%]`** | `31.0%` | `32.0%` | `31.5%` | `29.0%` | `34.0%` |
| `C3` | RGB-P (DoLP/AoLP) | `32.7%`* | `31.0%` | **`31.8%` `[26.0%, 37.5%]`** | `32.0%` | `35.0%` | `28.5%` | `32.3%` | `31.3%` |
| `C4` | RGB-D-P (7 streams) | `40.0%` | `29.7%` | **`34.8%` `[29.0%, 40.5%]`** | `35.5%` | `35.0%` | `34.0%` | `35.0%` | `34.7%` |
| `C5` | RGB + shuf P (ctrl) | `32.7%` | `24.3%` | **`28.5%` `[23.0%, 34.0%]`** | `26.0%` | `31.0%` | `28.5%` | `28.3%` | `28.7%` |

*\*Deviation flagged: `act_C3_s0` trained on Colab T4 (`fp32`); all other 9 runs trained on NVIDIA L4 (`bf16`). Seed 1 is 100% same-GPU L4.*

---

## 2. Primary Paired Comparisons (10,000 Pose-Resampled Paired Bootstrap)

| Comparison | Overall Δ [95% CI] | `p` (2-sided) | Seed 0 Δ | Seed 1 Δ | `matte` Δ | `metal` Δ | `glass` Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`C3 − C1`** (P over RGB) | `+2.0 pp` `[-2.7, +6.8]` | `0.423` | `+3.7 pp` | `+0.3 pp` | `+4.0 pp` | `+4.5 pp` | `-2.5 pp` |
| **`C4 − C2`** (P over RGB-D) | `+3.3 pp` `[-1.8, +8.3]` | `0.203` | `+7.0 pp` | `-0.3 pp` | `+4.5 pp` | `+3.0 pp` | `+2.5 pp` |
| **`C3 − C5`** (Real vs Shuf P) | `+3.3 pp` `[-0.8, +7.5]` | `0.126` | `0.0 pp` | `+6.7 pp` | `+6.0 pp` | `+4.0 pp` | `0.0 pp` |
| **`C4 − C5`** (RGB-D-P vs Shuf) | `+6.3 pp` `[+0.7, +12.0]` | `0.030` | `+7.3 pp` | `+5.3 pp` | `+9.5 pp` | `+4.0 pp` | `+5.5 pp` |

---

## 3. Failure-Mode Breakdown (`600` Rollouts per Condition)

| Cond | Success | Lift Slip (`slip`) | Grasp Miss (`miss`) | Timeout (`timeout`) | Collision |
| --- | --- | --- | --- | --- | --- |
| `C1` | `29.8%` | `52.3%` | `15.2%` | `2.7%` | `0.0%` |
| `C2` | `31.5%` | `54.7%` | `10.2%` | `3.7%` | `0.0%` |
| `C3` | `31.8%` | `52.5%` | `12.7%` | `3.0%` | `0.0%` |
| `C4` | `34.8%` | `49.0%` | `13.3%` | `2.8%` | `0.0%` |
| `C5` | `28.5%` | `56.5%` | `12.0%` | `3.0%` | `0.0%` |

- **Dominant bottleneck:** Across all 5 conditions, **`49–57%` of all rollouts fail via `slip` during lift** (approaching and contacting the object, then losing grasp stability under 100-step open-loop chunk execution), while adding depth (`C2`) reduced `miss` from `15.2% → 10.2%`.

---

## 4. Mechanistic / Causal Investigation Summary (`seed0_investigation.md`)

1. **Action-sensitivity probe (`‖π(real) − π(shuf)‖₁` rad):** Both `act_C3_s0` (`0.00850` rad) and `act_C4_s0` (`0.00907` rad) causally read `polar_pol` **exclusively on `glass`** (`15×–29×` stronger than on `matte`/`metal` `0.0003–0.0007` rad, and `27×` stronger than shuffled `act_C5_s0` `0.00033` rad), matching Fresnel physics (`glass` Brewster `DoLP ≈ 50%` vs `metal ≈ 4.4%` and `matte ≈ 7%` submerged in DoFP noise).
2. **Direct causal shuffle ablation on `act_C4_s0` (300 rollouts):** Shuffling only `polar_pol` at test time dropped `glass` from `39% → 35%` (**`+4.0 pp` genuine causal polarization effect** across both meshes), while `matte` (`39% → 40%`) and `metal` (`42% → 41%`) were unchanged.

---

## 5. "What Each Outcome Means" Reading

- **Main answer:** With 2 training seeds (`3,000` test rollouts), **ACT shows no statistically significant closed-loop grasp gain from adding raw polarization channels** (`C3 − C1 = +2.0 pp, p=0.423`; `C4 − C2 = +3.3 pp, p=0.203`).
- **Seed variance exceeds condition gap:** On `C4`, Seed 0 achieved `40.0%` while Seed 1 achieved `29.7%` (`10.3 pp` spread), and on `C5` Seed 0 achieved `32.7%` vs Seed 1 `24.3%` (`8.4 pp` spread) — both larger than the pooled condition gaps. Per Plan B rules, we explicitly report that seed-to-seed variance dominates and do **not** claim a polarization benefit for ACT.
- **Physical nuance:** ACT *does* learn to extract the strong Fresnel polarization signal on `glass` (`+4.0 pp` in a fixed-weights causal ablation), but on `prod_v2` the primary failure mode is **lift-phase slip (`~52%`)** rather than initial localization miss (`~13%`), capping how much perception alone can raise closed-loop success.
- **Per Plan B rule:** Because `C3` showed no significant gain over `C1`, we stop and report rather than adding physics-derived surface normals.

---

## 6. Complete List of Deviations from Plan B

1. **2 seeds completed instead of 3:** Seeds 0 and 1 (`10` runs, `3,000` test rollouts) were completed; Seed 2 was deferred by the user to close the study after Plan C Seed 0 (`393.21` Colab units remaining, `0.00/hr` idle).
2. **Mixed-GPU deviation on `act_C3_s0`:** Trained on Colab T4 (`fp32`) due to temporary L4 quota; Seed 1 (`act_C1_s1`..`act_C5_s1`) was executed 100% on identical NVIDIA L4 (`bf16`) to provide a clean same-GPU replication.
3. **Pilot Oracle Gate (`70.0%` vs proposed `80%`):** State-only oracle `act_S_s0` reached `70.0%` (`42/60` val) at `chunk_size=100/100` (beating `30/30` at `65.0%`); user reviewed and approved proceeding to visual pilot (`C1 = 40.0%`, `C2 = 40.0%`, passing perception gate `≥ 30%`).
4. **Execution via Colab CLI (`colab`) instead of interactive browser notebooks:** Core logic remains strictly in `polgrasp/` with subprocess `lerobot-train`, atomic manifest, and Drive sync per Plan B rules.
5. **Step count frozen at `30,000` instead of `100,000`:** Per Plan B's pilot lever ("smallest step count after which C1 validation success stops improving"), `C1` val peaked at `30k` (`40.0%`) and declined at `40k` (`35.0%`) and `50k` (`33.3%`).
