# Plan D — Task T4 Report: M2 Physics-Stratified Analysis

- **Date:** 2026-12-19
- **Data:** `300` initial eval observations (`2 meshes × 50 poses × 3 materials`, [m2_physics_covariates.jsonl](m2_physics_covariates.jsonl)) joined with `4,200` main-grid rollouts (`ACT C1..C5` Seed 0+1 = `3,000`; `SmolVLA V1, V3a, V3b, V5` Seed 0 = `1,200`).
- **Full JSON:** [m2_stratified_summary.json](m2_stratified_summary.json)

---

## 1. Object-Mask Physics Covariates by Material (`300` eval frames)

| Material | `mean_dolp` | `frac_dolp_gt_025` | `median_aoi_deg` | `frac_near_brewster` (`56.3°±10°`) | `specular_frac` (`cos≥0.85`) | `depth_valid_frac` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`matte`** | `0.1135` | `11.3%` | `49.5°` | `30.1%` | `20.3%` | **`96.4%`** |
| **`metal`** | `0.0779` | `0.4%` | `49.5°` | `30.1%` | `20.3%` | **`92.3%`** |
| **`glass`** | **`0.3001`** | **`60.6%`** | `49.5°` | `30.1%` | `20.3%` | **`25.8%`** |

The simulator physics behave as designed: `glass` exhibits ~`3–4×` higher DoLP than `matte`/`metal` and loses `74.2%` of valid object depth pixels under corruption, while pose-geometry covariates (`median_aoi_deg`, `frac_near_brewster`, `specular_frac`) are identical across materials by paired-pose design.

---

## 2. Tercile Stratification & Pose-Clustered Interaction Regressions (`success ~ condition * covariate`)

Standard errors are CR1 pose-clustered by `(mesh, pose_id)` (`100` clusters). `beta_int` is the interaction slope per 1-SD increase in the covariate.

| Covariate (Tercile Cutoffs) | Pair | Low Δ | Mid Δ | High Δ | `beta_int` | `p` (clustered) | Pre-Registered Hypothesis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mean_dolp`** (`0.091, 0.165`) | `C3 − C1` | `+4.5 pp` | `+4.0 pp` | `-2.5 pp` | `-0.0341` | `0.0159` | **Not supported** (opposite sign) |
| | `C4 − C2` | `+3.0 pp` | `+4.5 pp` | `+2.5 pp` | `-0.0006` | `0.9725` | **Not supported** (flat) |
| | **`V3a − V1`** | `-11.0 pp` | `-10.0 pp` | **`+10.0 pp`** | **`+0.0863`** | **`0.0031`** | **Supported** (driven by `V1` glass drop) |
| | `V3b − V1` | `-4.0 pp` | `-3.0 pp` | `0.0 pp` | `+0.0135` | `0.5757` | Not supported (NS) |
| **`frac_dolp_gt_025`** (`0.054, 0.254`) | `C3 − C1` | `+4.5 pp` | `+4.0 pp` | `-2.5 pp` | `-0.0346` | `0.0153` | Not supported |
| | `C4 − C2` | `+3.0 pp` | `+4.5 pp` | `+2.5 pp` | `-0.0001` | `0.9946` | Not supported |
| | **`V3a − V1`** | `-10.0 pp` | `-11.0 pp` | **`+10.0 pp`** | **`+0.0877`** | **`0.0024`** | **Supported** |
| | `V3b − V1` | `-3.0 pp` | `-4.0 pp` | `0.0 pp` | `+0.0151` | `0.5316` | Not supported |
| **`depth_valid_frac`** (`0.716, 0.942`) | `C3 − C1` | `-2.5 pp` | `+3.0 pp` | `+5.5 pp` | `+0.0313` | `0.0318` | Not supported (advantage at high valid depth) |
| | `C4 − C2` | `+2.5 pp` | `+1.0 pp` | `+6.5 pp` | `+0.0054` | `0.7524` | Not supported |
| | **`V3a − V1`** | **`+10.0 pp`** | `-11.0 pp` | `-10.0 pp` | **`-0.0971`** | **`0.0015`** | **Supported** (stronger where depth is lost) |
| | `V3b − V1` | `0.0 pp` | `-1.0 pp` | `-6.0 pp` | `-0.0173` | `0.4838` | Not supported |
| **`median_aoi_deg`** (`47.3°, 50.3°`) | `C3 − C1` / `C4 − C2` / `V3a − V1` | `+5.9` / `+3.9` / `0.0` | `-0.5` / `+0.5` / `-6.1` | `+0.5` / `+5.5` / `-5.0` | NS | `≥ 0.245` | No interaction |
| **`frac_near_brewster`** (`0.274, 0.329`) | `C3 − C1` / `C4 − C2` / `V3a − V1` | `+2.9` / `+2.0` / `-3.9` | `+4.5` / `+3.0` / `-3.0` | `-1.5` / `+5.0` / `-4.0` | NS | `≥ 0.140` | No interaction |
| **`specular_frac`** (`0.179, 0.245`) | `C3 − C1` / `C4 − C2` / `V3a − V1` | `+2.0` / `+11.8` / `-4.9` | `-0.5` / `-4.0` / `0.0` | `+4.5` / `+2.0` / `-6.1` | NS | `≥ 0.105` | No interaction |

---

## 3. Interpretation & Failure Types
- **Why `V3a − V1` shows a significant positive DoLP / lost-depth interaction (`p ≤ 0.003`):** On `glass` (high DoLP, `25.8%` depth valid), `V1` drops sharply while `V3a` holds steady (`+10.0 pp` advantage in the highest-DoLP / lowest-depth-validity tercile). Interpreted jointly with **M1** (where `V3a` `I1_shuffle` is null), this gain reflects `V3a` avoiding RGB specular confusion in `camera2` rather than decoding pose from polarization.
- **Why ACT `C3 − C1` does not grow with DoLP:** ACT's `C1` RGB baseline already achieves `31%` on `glass`, so `C3` does not outperform `C1` in the highest-DoLP tercile (`-2.5 pp`), even though **M1** and **M4** show `C3` does read glass polarization (`-5.5 pp` pooled drop when shuffled, `1.70×` glass object saliency enrichment).
- Full tercile failure-type breakdowns (`miss`, `slip`, `collision`, `timeout`) are stored in [m2_stratified_summary.json](m2_stratified_summary.json).
