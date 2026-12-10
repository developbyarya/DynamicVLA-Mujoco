# Plan B T7 — Seed 0 Review & STOP Gate (`act_C1_s0` .. `act_C5_s0`)

- **Status**: **STOP GATE — WAITING FOR USER DECISION BEFORE SEEDS 1 & 2**
- **Date**: 2026-12-10
- **Dataset**: Canonical 5/5 `prod_v2` (`600` eps, `train=160 / val=20 / test=20` pose seeds)
- **Evaluation Protocol**: Fixed `eval_poses.json` (`50` feasible 5/5 poses/mesh × `2` meshes × `3` materials = **`300` rollouts/condition**, `1,500` total rollouts), frozen ACT config (`chunk_size=100, n_action_steps=100, steps=30,000, bs=32, 240×320, lr=1e-5`).
- **Active Colab GPUs**: **`0`** (`planb_s0_c5` stopped cleanly; **`0.00/hr`**)
- **Colab Compute Units**: Remaining **`460.48` units** (`~85.7` units spent across `C1` pilot/confirm + all 5 Seed 0 runs including 1 Colab 24h reset & 1 disconnect recovery).

---

## 1. Seed 0 Complete Comparison (`300` Held-Out Test Rollouts per Condition)

95% bootstrap confidence intervals computed via `10,000` pose-level resamples over the `100` unique `(mesh, pose_id)` test poses (`reports/planb/results_s0/seed0_bootstrap_stats.json`).

| Condition | Streams | GPU | Overall (`300`, 95% CI) | `matte` (`100`) | `metal` (`100`) | `glass` (`100`) | `2-bottle3` (`150`) | `38-glass5` (`150`) | Grasp Attempt | `miss / slip / to / col` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`act_C1_s0` (RGB)** | 3 | L4 | **`29.0%`** `[21.0, 37.0]` (`87`) | `26.0%` | `30.0%` | `31.0%` | `24.7%` | `33.3%` | `79.7%` | `51 / 152 / 10 / 0` |
| **`act_C2_s0` (RGB-D)** | 6 | L4 | **`33.0%`** `[24.7, 41.7]` (`99`) | `34.0%` | `31.0%` | `34.0%` | `29.3%` | `36.7%` | `86.7%` | `33 / 161 / 7 / 0` |
| **`act_C3_s0` (RGB-P)** | 4 | **T4*** | **`32.7%`** `[24.7, 41.0]` (`98`) | `33.0%` | `36.0%` | `29.0%` | `28.7%` | `36.7%` | `80.7%` | `48 / 144 / 10 / 0` |
| **`act_C4_s0` (RGB-D-P)** | 7 | L4 | **`40.0%`** `[31.7, 48.3]` (`120`) | **`39.0%`** | **`42.0%`** | **`39.0%`** | **`38.7%`** | **`41.3%`** | `82.7%` | `45 /` **`128`** `/ 7 / 0` |
| **`act_C5_s0` (RGB+shuf P)** | 4 | L4 | **`32.7%`** `[24.7, 40.7]` (`98`) | `30.0%` | `34.0%` | `34.0%` | `28.0%` | `37.3%` | `82.3%` | `43 / 149 / 10 / 0` |

*Median `steps_to_success` = `62.0` across all 5 conditions. Zero table collisions (`col = 0`) across all `1,500` rollouts.*

---

## 2. Primary Paired Per-Pose Bootstrap Comparisons (`10,000` Resamples)

| Comparison | Overall Δ (95% CI, `p`) | `matte` Δ (`p`) | `metal` Δ (`p`) | `glass` Δ (`p`) | Interpretation |
| --- | --- | --- | --- | --- | --- |
| **`C3 − C1`** (RGB-P vs RGB) | `+3.7 pp` `[-4.0, +11.3]` (`p=0.348`) | `+7.0 pp` (`p=0.186`) | `+6.0 pp` (`p=0.189`) | `-2.0 pp` (`p=0.763`) | **No gain on glass**; overall not significant |
| **`C3 − C5`** (real P vs shuffled P) | **`0.0 pp`** `[-6.7, +6.7]` (`p=0.992`) | `+3.0 pp` (`p=0.611`) | `+2.0 pp` (`p=0.715`) | `-5.0 pp` (`p=0.271`) | **RED FLAG**: real `C3` == shuffled `C5` (`98/300` each) |
| **`C5 − C1`** (4th stream control) | `+3.7 pp` `[-2.3, +10.0]` (`p=0.246`) | `+4.0 pp` (`p=0.339`) | `+4.0 pp` (`p=0.379`) | `+3.0 pp` (`p=0.600`) | Uninformative 4th stream matches entire `C3 − C1` shift |
| **`C4 − C2`** (RGB-D-P vs RGB-D) | **`+7.0 pp`** `[-1.0, +15.0]` (`p=0.093`) | `+5.0 pp` (`p=0.313`) | **`+11.0 pp`** `[+2.0, +20.0]` (**`p=0.019`**) | `+5.0 pp` (`p=0.461`) | **Statistically significant `+11.0 pp` gain on `metal`**, `-33` fewer slips |
| **`C4 − C1`** (RGB-D-P vs RGB) | **`+11.0 pp`** `[+2.7, +19.3]` (**`p=0.012`**) | **`+13.0 pp`** (`p=0.014`) | **`+12.0 pp`** (`p=0.032`) | `+8.0 pp` (`p=0.150`) | Significant overall, matte, and metal |
| **`C2 − C1`** (RGB-D vs RGB) | `+4.0 pp` `[-4.7, +12.7]` (`p=0.356`) | `+8.0 pp` (`p=0.118`) | `+1.0 pp` (`p=0.925`) | `+3.0 pp` (`p=0.657`) | Depth reduces `miss` (`51 → 33`), strongest on `matte` (`+8 pp`) |

---

## 3. Honest Scientific Reading & Plan B Diagnostic Flags

1. **Plan B Negative-Control Alert (`C3 ≈ C5`, `32.7%` vs `32.7%`)**:
   - Plan B explicitly mandates: *"A large polarization gain on matte, or C5 close to C3, is treated as a possible pipeline artifact and investigated before any claim (proxy shortcut, extra capacity rather than signal)."*
   - On Seed 0, **`C3` (RGB-P) shows NO advantage over `C5` (RGB + shuffled P)** (`Δ = 0.0 pp`, `p = 0.992`; on `glass`, `C3 = 29% < C5 = 34%`). Furthermore, `C3`'s largest delta vs `C1` was on `matte` (`+7.0 pp`).
   - **Confound to note**: `act_C3_s0` trained on **Tesla T4 (`fp16`)** (with 1 resume from `027500`), whereas `C1, C2, C4, C5` trained on **NVIDIA L4 (`bf16`)**. Per Update 1 Rule 4, Seeds 1 & 2 MUST keep all 5 conditions of a seed on the **exact same GPU**.
2. **Compelling `C4` (RGB-D-P) Signal (`40.0%` vs `C2` `33.0%`) — Needs Multi-Seed Verification**:
   - On L4 (`bf16`, same GPU as `C2`), adding `polar_pol` on top of RGB-D (`C4` vs `C2`) gave **`+7.0 pp` overall (`p=0.093`)** and a **statistically significant `+11.0 pp` on `metal` (`p=0.019`)**, dropping `slip` failures from `161 → 128` (`-33` slips).
   - However, because `matte` also rose `+5.0 pp` (`34% → 39%`) and single-seed variance can easily span `5–7 pp`, we cannot yet distinguish genuine Depth+Polarization complementarity from extra-token capacity / seed luck without **Seeds 1 & 2** (all conditions on identical GPU per seed).
3. **Rule on Physics-Derived Normals**: Per Plan B (*"if C3 shows no gain over C1, the agent stops and reports rather than adding the physics-derived normals condition by itself"*), execution is **STOPPED HERE** without modifying the dataset or conditions.

---

## 4. Deviations Recorded (Seed 0)

1. **Mixed GPU inside Seed 0**: `act_C3_s0` ran on Tesla T4 (`fp16`, `batch_size=32, steps=30,000`) because Colab refused a 2nd L4 & A100; `C1, C2, C4, C5` ran on NVIDIA L4 (`bf16`). All future seeds (Seed 1, Seed 2, Plan C) will strictly enforce Update 1 Rule 4 (all paired conditions of one seed on the exact same GPU).
2. **`act_C1_s0` checkpoint reuse**: Reused `act_C1_s0_pilot100/checkpoints/030000` (verified identical seed `0`, `480` train eps, `chunk=100/100`, `bs=32`, `bf16`, `lr=1e-5`, `scheduler=None`).
3. **Mid-run resumes**: `act_C3_s0` resumed cleanly at `027500` (T4 → T4) and `act_C4_s0` resumed cleanly at `017500` (L4 → L4 after 24h Colab VM limit); both verified continuous optimizer/dataloader state.

---

## 5. Compute Budget & Next-Step Options for User Decision

- **Remaining Colab Balance**: **`460.48` compute units** (`0.00/hr`, 0 active VMs).
- **Estimated Cost for Seeds 1 & 2 (10 runs on L4 @ `30k` steps, `2.73 units/hr`)**: `~128 units` total (`~64 units` per seed — comfortably covered by your `460.48` units, or much faster in parallel with `vast-4090` per Update 1!).
- **Plan C T1 Bonus Completed**: `reports/vla/smolvla_flags.md` is already verified on L4 (`lerobot 0.7.0`: `chunk_size=50, n_action_steps=50, max_state_dim=32, max_action_dim=32, freeze_vision_encoder=True, train_expert_only=True`).

**Options waiting for your call:**
1. **Proceed with Seeds 1 & 2 (T8)** — keeping all 5 conditions of each seed strictly on the **same GPU** (e.g., Seed 1 on `colab-l4` and Seed 2 on `vast-4090`, plus optionally re-running `act_C3_s0` on L4 `bf16` for 100% GPU parity in Seed 0!).
2. **Start Plan C (SmolVLA) Stage 0 & 1 (T3: zero-shot plumbing + 3–5 ep overfit test)** on `colab-l4` right now (takes ~1–2 h / ~3–5 units) in parallel with `vast-4090` (T-P1) once you share the 4090 SSH details.
3. **Investigate `C3 ≈ C5` & `C4 > C2` first** before spending on Seeds 1 & 2 (e.g., inspect `act_C3_s0` vs `act_C4_s0` vs `act_C5_s0` videos on Drive, or run a single `C4_shuffled_P` control to test whether `C4`'s `+7 pp` over `C2` is true polarization vs 7-stream capacity!).
