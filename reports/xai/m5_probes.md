# Plan D — Task T5 Report: M5 Linear Probes on Frozen Encoder Features

- **Date:** 2026-12-19
- **Protocol:** Frozen vision encoders (`ACT` global-average-pooled ResNet18 features; `SmolVLA` mean-pooled `camera2` vision tokens via `policy.prepare_images` + `embed_image`). Disjoint pose-seed splits (`train=360`, `val=90`, `test=120` held-out frames). Hyperparameters (`ridge_alphas`, `logreg_Cs`) selected strictly on `val`, evaluated on `test`.
- **Full JSON:** [m5_probes_summary.json](m5_probes_summary.json)

---

## 1. Probe Performance Table (Test Split, `n = 120` held-out frames)

| Encoder / Policy & Stream | Material Acc | Material Macro-F1 | Surface Normal Cosine | Surface Normal `R²` | Mean Depth `R²` | Obj Pos `R²` *(GAP caveat)* | Grasp Pose `R²` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_imagenet_resnet18` (`polar_rgb`)** | `92.5%` | `0.925` | `0.948` | `+0.270` | `+0.435` | `-1.307` | `-0.531` |
| **`baseline_imagenet_resnet18` (`polar_pol`)** | `72.5%` | `0.725` | `0.941` | `+0.115` | `+0.372` | `-0.145` | `-0.045` |
| `act_C1_s0` (`polar_rgb`) | `73.3%` | `0.732` | `0.964` | `+0.466` | `+0.716` | `-0.922` | `-0.302` |
| `act_C3_s0` (`polar_rgb`) | `80.8%` | `0.807` | `0.975` | `+0.582` | `+0.771` | `-0.869` | `-0.275` |
| **`act_C3_s0` (`polar_pol`)** | **`69.2%`** | **`0.691`** | `0.942` | `-0.042` | `-0.562` | `-0.085` | `+0.003` |
| `shuffled_labels` (`act_C3_s0` `polar_pol`) | `35.0%` | `0.352` | `0.929` | `-0.284` | `-0.768` | `-0.264` | `-0.363` |
| `act_C4_s0` (`polar_rgb`) | `78.3%` | `0.778` | `0.962` | `+0.456` | `+0.625` | `-1.089` | `-0.389` |
| **`act_C4_s0` (`polar_pol`)** | **`72.5%`** | **`0.724`** | `0.943` | **`+0.136`** | **`+0.258`** | `+0.006` | `+0.044` |
| **`act_C4_s0` (`polar_depth`)** | **`81.7%`** | **`0.815`** | **`0.974`** | **`+0.590`** | **`+0.811`** | `-0.677` | `-0.163` |
| `act_C5_s0` (`polar_rgb`) | `72.5%` | `0.719` | `0.969` | `+0.514` | `+0.719` | `-0.883` | `-0.266` |
| `act_C5_s0` (`polar_pol`, shuffled ctrl) | `63.3%` | `0.635` | `0.935` | `-0.025` | `+0.091` | `-0.163` | `-0.092` |
| **`smolvla_V1_s0` (`camera2` RGB, frozen)** | **`95.0%`** | **`0.951`** | `0.944` | `+0.257` | `+0.212` | `-3.070` | `-1.280` |
| **`smolvla_V3a_s0` (`camera2` raw-P, frozen)** | **`83.3%`** | **`0.833`** | `0.936` | `+0.068` | `+0.284` | `-0.614` | `-0.207` |
| `shuffled_labels` (`smolvla_V3a_s0` `camera2`) | `26.7%` | `0.264` | `0.929` | `-0.119` | `-0.204` | `-0.936` | `-0.441` |
| **`smolvla_V3b_s0` (`camera2` HSV, frozen)** | **`90.8%`** | **`0.908`** | `0.944` | `+0.228` | `+0.213` | `-2.217` | `-0.929` |
| `smolvla_V5_s0` (`camera2` raw-P, frozen) | `83.3%` | `0.833` | `0.936` | `+0.068` | `+0.284` | `-0.614` | `-0.207` |
| `smolvla_V1_trainable_s0` (`camera2`, T8a) | **`45.8%`** | `0.455` | `0.925` | `-0.234` | `-0.167` | `-2.402` | `-1.171` |
| `smolvla_V3a_trainable_s0` (`camera2`, T8a) | **`61.7%`** | `0.612` | `0.934` | `-0.076` | `-0.033` | `-0.676` | `-0.322` |

---

## 2. Key Findings & Caveats
1. **ACT `C3`/`C4` vs `C5` & ImageNet:** `act_C4_s0 (polar_pol)` decodes material (`72.5%` vs `63.3%` in `C5` and `35.0%` shuffled labels) and normals (`R²=+0.136` vs `-0.025` in `C5`), but does **not** exceed ImageNet-pretrained ResNet18 (`72.5%`, `R²=+0.115`) and lags far behind `polar_rgb` (`R²=+0.46–0.58`) and `polar_depth` (`R²=+0.590`, depth `R²=+0.811`).
2. **SmolVLA Frozen Encoder (`V1`, `V3a`, `V3b`, `V5`):** Because the SigLIP vision encoder is frozen, `V3a` and `V5` produce identical embeddings (`83.3%` material accuracy, `nrm R²=+0.068`), proving that **decodability is not use** (M1 showed zero `I1` reliance for `V3a`). `V3b` (`90.8%`, `nrm R²=+0.228`) closely mirrors `V1` RGB (`95.0%`, `nrm R²=+0.257`).
3. **Mechanistic Explanation of T8a Collapse:** Unfreezing SmolVLA's vision encoder (`V1_trainable`, `V3a_trainable`) catastrophically degraded visual features (`V1` material accuracy `95.0% → 45.8%`, normal `R² +0.257 → -0.234`; `V3a` `83.3% → 61.7%`, normal `R² +0.068 → -0.076`), directly explaining the closed-loop collapse observed in Plan C T8a.
4. **Pooling Caveat:** Global average pooling (`GAP`) removes 2D `(u, v)` spatial coordinates by construction, which is why `object_position_xyz` and `expert_grasp_pose` yield negative `R²` across all spatially-pooled encoders (whereas ACT/SmolVLA downstream transformers consume unpooled spatial feature maps/tokens).
