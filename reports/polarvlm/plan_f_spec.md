# Plan F: PolarVLM-Style Dual-SigLIP Polarization Branch for SmolVLA

**Date:** 2026-12-28  
**Status:** Prepared & Ready (frozen config in [config/polarvlm.yaml](file:///home/developbyarya/Projects/mujoco/config/polarvlm.yaml); waits for Plan E T5 review before GPU execution)  
**Inspiration:** PolarVLM (`arXiv 2605.07574v2`) adapted from LLaVA VQA to `lerobot==0.7.0` `SmolVLAPolicy` without editing `lerobot`.

---

## 1. Scientific Questions & Relationship to Plans C–E

Plan C swapped the polar camera's RGB view (`camera2`) for polarization (`V3a`/`V3b`), Plan D proved frozen SigLIP ignores raw `V3a` and only reads luminance in `V3b`, and Plan E adds a lightweight CNN side-channel (`0.3M` params, `16` tokens) with physics auxiliary supervision (`Stage A` + `Stage B`).

**Plan F** tests the complementary **PolarVLM** hypothesis on the exact same `prod_v2` dataset (`480` train episodes, `300` paired evaluation rollouts, `eval_poses.json`):
1. **Shared 4th-Camera Question (`F2 vs F1`):** Did Plan C `V3a` fail because replacing `polar_rgb` removed RGB cues, or because frozen SigLIP cannot read raw polarization even as a dedicated 4th camera (`256` visual tokens = `192` RGB + `64` polar, zero new vision parameters)?
2. **Separate Polar SigLIP Branch Question (`F3 vs F2` & `F3 vs F4`):** Does giving SmolVLA a **second pretrained SigLIP + connector copy (`98.23M` params, `64` tokens)** trained in two stages (**Stage 1:** patch/pos embeddings + connector + LayerNorm + calibrated scale; **Stage 2:** pure-PyTorch LoRA `r=16, alpha=32` on attention `q/k/v/out_proj` + connector + norm + scale) under polar-RGB modality dropout (`p_drop = 0.30`) outperform:
   - the **shared frozen 4th-camera** baseline (`F2`), and
   - the **matched-capacity shuffled-polarization control** (`F4`)?
3. **Architecture Trade-Off (Plan E vs Plan F):** Compare lightweight physics-supervised CNN side-channel (`PolAdapter`, `0.3M`, `16` tokens) vs heavy pretrained ViT copy (`PolarSigLIPBranch`, `98.23M`, `64` tokens, action-loss + dropout only) on identical poses, seeds, GPU, and dtype.

---

## 2. Verified Architecture (`polgrasp/polarvlm/model.py`)

Verified directly against installed `SmolVLM2-500M-Video-Instruct` (`SmolVLMVisionConfig`, `hidden=768`, `12` layers, `text_hidden=960`):
- **RGB Stream (100% Frozen):** `wrist_rgb -> camera1`, `polar_rgb -> camera2`, `global_rgb -> camera3` → frozen SigLIP (`86.43M`) + connector (`11.80M`) → `192` tokens (`att_masks = 0`).
- **Polarization Stream (`observation.images.polar_pol_branch`):**
  - Input: `prod_v2` `polar_pol` (`[DoLP, 0.5·sin2θ+0.5, 0.5·cos2θ+0.5] ∈ [0, 1]`).
  - **Safe Polarization Scaling & Zero-Pad (`prepare_polar_image_for_siglip`):** Maps `ch0 = DoLP ∈ [0, 1]`, `ch1 = sin2θ ∈ [-1, 1]`, `ch2 = cos2θ ∈ [-1, 1]`, resizes `240×320 → 384×512` (aspect-preserved), and pads to `512×512` with **exact `0.0`** AFTER scaling (fixing the `pad_value=0 → -1.0` pitfall of standard `prepare_images()`).
  - **F2 (`mode="shared_4th_cam"`):** Passes through frozen shared RGB SigLIP + connector (`0` extra params) → `64` tokens (`att_masks = 0`).
  - **F3 / F4 (`mode="separate_branch"`):** Passes through `copy.deepcopy(vision_model)` + `copy.deepcopy(connector)` → `LayerNorm(960)` × learnable `scale` (calibrated via `calibrate_scale` on 1 RGB batch to match frozen RGB token RMS norm) → `64` tokens appended right after the `192` RGB tokens (`att_masks = 0`).
- **Two-Stage Schedule (matched `12,500` total steps = V1 & Plan E):**
  - **Stage 1 (`4,000` steps, `lr_branch = 1e-4`):** Train `vision_model.embeddings.{patch_embedding, position_embedding}`, `connector`, `norm`, `scale` + `lm_expert` & state/action projections.
  - **Stage 2 (`8,500` steps, `lr_branch = 5e-5`):** Freeze `embeddings`; attach pure-PyTorch zero-init `LoRALinear` (`r=16, alpha=32, dropout=0.05`) to all `12 × 4 = 48` `self_attn.{q_proj, k_proj, v_proj, out_proj}` layers; train LoRA + `connector` + `norm` + `scale` + `lm_expert`.
- **Neutral Polar-RGB Modality Dropout (`p_drop = 0.30`):** Applied ONLY to `camera2` (`polar_rgb`, set to `0.5 → 0.0` after `img*2-1`), keeping `wrist` (`camera1`) and `global` (`camera3`) intact so the robot is never blinded to its own gripper.
- **Anti-Leakage & PEFT Guards:** Strictly `480` train episodes via `splits.json`, train-only state/action stats, per-mesh `seed=20261222` derangement for `F4`, metadata saved as `polarvlm_config.json` + `polarvlm_branch.pt` (never `adapter_config.json`).

---

## 3. Conditions & Pre-Registered Primary Tests `(P)`

| ID | Mode | Polar Input | Stages | Role |
|---|---|---|---|---|
| **F1** | Existing `V1` baseline | None (`192` RGB tokens) | Existing ckpt | Reference baseline (`26.0%` overall / `18.0%` glass) |
| **F2** | `shared_4th_cam` | `polar_pol` via frozen RGB SigLIP | `12,500` steps | Shared-encoder 4th-camera control (`F3` must beat this!) |
| **F3** | `separate_branch` | `polar_pol` via dedicated SigLIP copy | `4,000` S1 + `8,500` S2 | **Main PolarVLM test** |
| **F4** | `separate_branch` | Shuffled `polar_pol` (per-mesh derangement) | `4,000` S1 + `8,500` S2 | Matched-capacity / dropout control |

**4 Primary Tests `(P)` (Holm-Bonferroni `α = 0.05`, `300` paired rollouts, `10,000` pose bootstrap resamples):**
1. `F3 vs F2` on `glass`
2. `F3 vs F2` on `metal`
3. `F3 vs F4` on `glass`
4. `F3 vs F4` on `metal`

*(Note: Pose bootstrap ignores training-seed variance for Seed 0; any `matte` drop > `10 pp` under `I1` shuffle is flagged as a possible artifact.)*

---

## 4. Projected Compute Budget on Vast A100 80GB (`bs=32, bf16`)

Using measured A100 80GB rates (`Plan E T4/T5`: `~2.45 st/s` for frozen-vision SmolVLA, `~11.2 min` per `300` rollouts with 8 thread-capped EGL workers):
- **T2 (Unit tests + 100-step Stage 1→2 smoke + 12-ro parallel eval):** `~4 min`
- **T3 (`F2` 4th-cam shared SigLIP, `12.5k` steps + `300` ro):** `~1.6 h` train (`~2.2 st/s` due to `256` tokens) + `~12 min` eval ≈ **`1.8 h`**
- **T4 (`F3` & `F4` separate SigLIP Stage 1→2, `12.5k` steps + `300` ro each):** `~2.1 h` train (`~1.65 st/s` with ViT backprop, `~22–28 GB` VRAM out of `80 GB`) + `~13 min` eval ≈ **`2.3 h` each** (`4.6 h` combined)
- **T5 (XAI verification on `F3` & `F4`: `I0` gate, `I1` shuffle, `M6` attention share):** `~25 min`
- **Firm Total (Seed 0, `F2 + F3 + F4` + XAI):** **`~6.8 A100 hours`** (can fit comfortably in a single Vast A100 80GB session; checkpoint sizes ~`1.25 GB` uncompressed / ~`850 MB` `.tar.zst` each).

---

## 5. Task List & Mandatory Stops

- `[x] T0–T1` Inspect installed `SmolVLMVisionConfig` module names, freeze [config/polarvlm.yaml](file:///home/developbyarya/Projects/mujoco/config/polarvlm.yaml), implement `polgrasp/polarvlm/` + unit tests. **STOP & wait for user approval after Plan E T5.**
- `[ ] T2` Run all 5 CUDA unit tests (`tests/test_polgrasp_planf_unit.py`) + 100-step Stage 1→2 smoke run on A100 80GB (measure exact `steps/s`, peak VRAM, checkpoint size, 12-ro parallel eval).
- `[ ] T3` Run **`F2`** (shared 4th camera) `12.5k` steps + `300` rollouts.
- `[ ] T4` Run **`F3`** (separate PolarVLM branch) and **`F4`** (shuffled-P control), each `4k` S1 + `8.5k` S2 + `300` rollouts; compute 4 Holm-Bonferroni primary tests. **STOP & review with user.**
- `[ ] T5` Run Plan D verification subset on `F3`/`F4` (`I0` gate, `I1` shuffle `300` ro on `F3` & `150` ro on `F4`, `M6` expert attention share, `M5` linear probes on `PolarSigLIPBranch` tokens).
- `[ ] T6` Write final `reports/polarvlm/summary.md` comparing **Plan C (slot-swap) vs Plan E (PolAdapter CNN) vs Plan F (PolarVLM dual-SigLIP)** side-by-side.
- `[ ] T7` Conditional Seeds 1–2 for `F2/F3/F4` (or OpenVLA 7B follow-up) ONLY if `F3` shows verified polarization reliance/benefit and user approves.
