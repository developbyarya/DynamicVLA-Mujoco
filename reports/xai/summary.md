# Plan D — Final Summary: Explanation & Mechanism Analysis of RGB-P Policies (ACT & SmolVLA)

- **Date:** 2026-12-20
- **Evaluator:** `colab-l4` (`NVIDIA L4`, `bf16`, `MUJOCO_GL=egl`, identical GPU & dtype across all Plan D runs)
- **Frozen Config:** [config/analysis.yaml](../../config/analysis.yaml) (frozen at T1 before any test execution)
- **Total Plan D Scale:** `11,700` closed-loop rollouts (`1,500` `I0` Gate + `6,300` M1 Interventions + `3,900` M3 Dose-Response) + `1,800` M1 offline frames + `300` M2 physics frames joined with `4,200` main-grid rollouts + `18` M5 linear probes + `8` M4 occlusion saliency maps with sanity checks.
- **Component Reports:**
  - T0 Inventory: [inventory.md](inventory.md)
  - T2 `I0` Gate & Offline Probe: [t2_i0_gate.md](t2_i0_gate.md)
  - T3 M1 Closed-Loop Interventions: [m1_interventions.md](m1_interventions.md)
  - T4 M2 Physics-Stratified Analysis: [m2_physics.md](m2_physics.md)
  - T5 M5 Linear Probes: [m5_probes.md](m5_probes.md)
  - T6 M4 Occlusion Saliency: [m4_saliency.md](m4_saliency.md)
  - T7 M3 Dose-Response: [m3_dose_response.md](m3_dose_response.md)
- **Key Figures:**
  - Executive XAI Overview (M1, M4, M5): [pland_xai_overview.png](figs/pland_xai_overview.png)
  - M3 Dose-Response Curves: [m3_dose_response_curves.png](figs/m3_dose_response_curves.png)
  - M4 Saliency Overlays: [ACT C3 pol](figs/m4_overlay_act_C3_s0__polar_pol.png), [SmolVLA V1](figs/m4_overlay_smolvla_V1_s0__camera2.png), [SmolVLA V3a](figs/m4_overlay_smolvla_V3a_s0__camera2.png), [SmolVLA V3b](figs/m4_overlay_smolvla_V3b_s0__camera2.png)

---

## 1. Master Claim–Evidence–Verdict Table (M1 to M5)

| Claim | Evidence (M1 to M5) | Direction | Verdict |
| :--- | :--- | :---: | :--- |
| **1. ACT (`C3`, `C4`) genuinely uses polarization on `glass`** | **M1 offline:** `I1_shuffle` is `15–20×` larger on `glass` (`0.071–0.121`, `2.6–5.2×` above `I0` noise) than `matte`/`metal` (`0.003–0.008`), while `C5` ctrl is `~0.005` (4/4 runs across 2 seeds). **M1 closed-loop:** `4/4` runs drop on `glass` (`-2, -3, -9, -6 pp`; pooled `C3 = -5.5 pp [-10.5, -1.0]`, `p_raw=0.030`; pooled `C4 = -4.5 pp [-9.5, 0.0]`), `matte = 0.0 pp`, `C5` ctrl flat; **however `0/12` individual-run primary tests survive 12-way Holm correction (`min p_holm = 0.264`)**. **M4:** `C3` (`1.70×`) & `C4` (`1.25×`) enrich object saliency strictly on `glass` (`matte`/`metal < 1.0×`; `C5` `0.87×`), passing deletion (`100%` at `k=20%`) & weight-shuffle (`|ρ| ≤ 0.017`) checks. **M3a:** high pol noise degrades `C3` glass `30% → 18%` and `C4` glass `34–36% → 26–28%`, while `C5` is immune (`32–38%`). | Positive, glass-specific, modest magnitude | **Partially supported** *(consistent mechanistic reliance across M1/M3/M4, but individual-run closed-loop `I1` does not survive 12-way Holm)* |
| **2. Polarization is ACT's primary localization cue** | **M1 context ablations:** shuffling `polar_rgb` drops `C3` `-21.3 pp` (`25.3% → 4.0%`) and `C4` `-18.0 pp`; shuffling `polar_depth` drops `C4` `-28.7 pp` (`34.7% → 6.0%`); shuffling `polar_pol` (`I1`) is **5–10× smaller** (`-1.0` to `-4.7 pp` overall). **M5:** `polar_rgb` (`nrm R² = +0.46–0.58`) and `polar_depth` (`nrm R² = +0.59, dep R² = +0.81`) encode far richer 3D geometry than `polar_pol` (`nrm R² = -0.04 to +0.14`). | Strongly negative (RGB & depth dominate) | **Not supported** *(polarization is a secondary glass-specific cue, 5–10× weaker than RGB/depth)* |
| **3. ACT polarization advantage grows with DoLP / lost depth** | **M2:** `C3 − C1` is `+4.5 pp` (low DoLP) vs `-2.5 pp` (high DoLP, `p=0.016`), `C4 − C2` is flat (`+3.0 / +4.5 / +2.5 pp`, `p=0.97`); no Brewster/specular interaction (`p ≥ 0.10`). **M3b:** under extreme `100%` test-time depth dropout (`s=1.0`), `C4` does retain an `+8.0 pp` overall (`+4.0 pp` glass) cushion over `C2` (`32%` vs `24%`). | Null/opposite in nominal M2; positive cushion in extreme M3b | **Not supported** *(in nominal evaluation; modest robustness cushion only at `100%` depth loss)* |
| **4. SmolVLA `V3a` (frozen encoder, raw channels) uses polarization** | **M1 offline:** `I1_shuffle` (`0.227` glass) is below `I0` flow-matching noise floor (`0.318`). **M1 closed-loop:** `I1_shuffle` is null (`glass -5.0 pp [-13, +2]`, `p_holm=1.0`, `overall -0.7 pp`); `camera3` global RGB dominates (`-25.3 pp`, collapsing to `1.3%`). **M2:** `V3a − V1` shows `+10 pp` in high-DoLP/glass tercile (`p=0.003`), but driven by `V1` falling on glass rather than `V3a` decoding polarization. **M5:** `V3a` and `V5` produce identical frozen embeddings (`83.3%` mat acc). **M3a:** flat across `2×–8×` noise (`24–26%`). | Null closed-loop reliance | **Not supported** *(pre-registered M1 verdict: no reliance on raw polarization)* |
| **5. SmolVLA `V3b` (HSV pseudo-color) uses polarization physics** | **M1 offline:** massive `I1_shuffle` across ALL materials (`0.70–0.75`), yet `I6_cross_material` (`0.26–0.29`) equals `I0` noise floor (`0.27`). **M1 closed-loop:** **negative control `matte` collapses `-23.0 pp [-32, -14]`** (worse than `glass -9.0 pp`), and `I2_neutral` collapses `matte -22.0 pp`. **M4:** `V3b` object saliency (`1.77× / 1.89× / 1.51×`) mirrors `V1` RGB (`1.77× / 1.89× / 1.74×`). **M5:** `V3b` (`90.8%` mat acc) mirrors `V1` RGB (`95.0%`). | Artifact (luminance silhouette, not polarization) | **Not supported** *(decisively refuted as a `V=luminance` RGB-silhouette artifact)* |
| **6. Unfreezing SmolVLA's vision encoder (T8a) enables polarization features** | **M5:** unfreezing `393M` VLM params at `bs=8, lr=1e-4` degraded visual representations severely (`V1` `mat_acc 95.0% → 45.8%`, `nrm R² +0.257 → -0.234`; `V3a` `83.3% → 61.7%`, `nrm R² +0.068 → -0.076`), directly explaining T8a's closed-loop collapse (`26% → 8%` and `22% → 2.3%`). | Strongly negative (representation collapse) | **Not supported** *(catastrophic visual feature degradation under small-batch unfreezing)* |
| **7. Frozen encoder decodability implies policy use** | **M5 vs M1:** ImageNet ResNet18 (`72.5%` mat acc on `polar_pol`) and frozen SmolVLA `V3a`/`V5` (`83.3%` mat acc) linearly decode material and depth well above shuffled labels (`26.7–35.0%`), yet `V3a` and `C5` show zero closed-loop `I1` reliance. | Decoupled | **Not supported** *(confirms decodability ≠ use; causal M1 interventions are essential)* |

---

## 2. Executive Synthesis: Why Polarization Helps Only Modestly Here

1. **ACT learns a real, glass-specific polarization signal — but it is secondary.** Across **M1** (offline + closed-loop), **M3a** (noise sweep), and **M4** (object saliency enrichment), ACT `C3` and `C4` consistently attend to and use polarization **specifically on `glass`** (zero effect on `matte`, zero effect in `C5` controls). However, context ablations (**M1**) and geometry probes (**M5**) prove that ACT relies **5–10× more heavily** on `polar_rgb` (`-18` to `-21 pp`) and `polar_depth` (`-29 pp`). Because `polar_rgb` still provides usable silhouettes/edges on simulated glass, polarization acts as an auxiliary cue (`~4.5–5.5 pp` on glass; `+8 pp` cushion when depth is 100% lost) rather than a primary bottleneck.
2. **Pretrained frozen-encoder VLAs (SmolVLA) face an encoding–adaptation dilemma.** Raw polarization (`V3a`) is ignored by the frozen RGB-pretrained SigLIP encoder (**M1** null); pseudo-color HSV (`V3b`) is read purely for its `V=luminance` silhouette (**M1** `matte` collapses `-23 pp`, `I6 == noise floor`, **M4** mirrors `V1`); and naively unfreezing the encoder on ~600 episodes (**T8a**) destroys pretrained visual features (**M5**). Exploiting polarization in a VLA likely requires a lightweight trainable polarization adapter/stem rather than raw channel swapping or full VLM unfreezing.

---

## 3. Mandatory Caveats

1. **Attribution is correlational:** M4 occlusion saliency and M5 linear probes cannot by themselves prove causal use; all causal claims rest on M1 closed-loop interventions and M3 dose-response sweeps.
2. **Pose bootstrap ignores training-seed variance:** All 95% CIs resample held-out poses (`10,000` resamples); ACT results come from **2 training seeds** (`s0`, `s1`) and SmolVLA results from **1 training seed** (`s0`). Seed-to-seed spread in ACT `C3` glass `I1` (`-2.0 pp` vs `-9.0 pp`) is substantial.
3. **Frozen RGB encoder saliency:** M4 saliency on SmolVLA (`V1`, `V3a`, `V3b`) reflects features of a frozen RGB-pretrained vision encoder (`SigLIP`), not polarization-trained filters.
4. **M5 Global Average Pooling (GAP):** Mean-pooling spatial feature maps/tokens removes 2D `(u, v)` object coordinates by construction, yielding negative `R²` on `object_position_xyz` and `expert_grasp_pose` across all encoders (whereas downstream ACT/SmolVLA transformers consume unpooled spatial grids/tokens).
5. **M3 test-time robustness vs train-time sweeps:** All models were trained at nominal corruption; M3 measures test-time robustness (including OOD sensitivity at `0×` noise and `0.0` depth edge-dropout), not performance achievable by retraining at each corruption level.
6. **Simulation proxy:** Polarization is computed from a single-bounce Fresnel proxy + DoFP noise model; real transparent-object optics (multi-bounce refraction, ambient polarization) are outside Plan D scope.

---

## 4. Complete Deviation Log (T0–T7)

1. **Hardware NVIDIA EGL ICD registration on newer Colab containers:** During T3 (`pland_xai4` cells `[14..16]`), Colab's updated container omitted `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, temporarily falling back to Mesa `llvmpipe` (`~102 s/ro`, identical OpenGL rendering, zero policy/dtype change). Registering `/usr/lib64-nvidia/libEGL_nvidia.so.0` restored hardware `NVIDIA L4/PCIe/SSE2` EGL (`~17–20 s/ro`) for all remaining T3, T4–T6, and T7 runs.
2. **SmolVLA M4 mask/frame reduction (pre-registered rule):** Speed probe measured `37.7–39.6 s/frame` at `N=100` (`> 3.0 s/frame` threshold in `config/analysis.yaml`); per pre-registered fallback, SmolVLA M4 used `N=40` masks on `60` balanced frames (`~16 s/frame`).
3. **M5 pose-seed bank size:** Used `360 train / 90 val / 120 held-out test` disjoint pose-seeded frames rendered directly from `PolSimEnv` (zero pose overlap, exact simulator normals/depth/material ground truth) rather than decoding `prod_v2` video frames, avoiding video compression artifacts in ground-truth normal/depth targets.
4. **No changes** were made to `prod_v2`, any trained checkpoints, `sim.py`, `pol_env.py`, `pol_proxy.py`, `depth_corruption.py`, `config/train*.yaml`, or `config/analysis.yaml` after T1 freeze.

---

## 5. Compute Accounting (Plan D Total)
- **Starting Colab Balance (pre-T2):** `~363.87` units (plus mid-run monthly refresh `+180` units).
- **Ending Colab Balance (post-T7):** **`361.48` compute units** (`Usage rate: 0.00/hr`, `0` active VMs).
- **Actual Plan D GPU spend:** ~`182` units across `11,700` closed-loop rollouts + M2/M4/M5 (slightly above `166.5` estimate solely due to the temporary `llvmpipe` fallback on 3 cells before the EGL fix).
