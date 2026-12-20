# Plan D — Task T7 Report: M3 Test-Time Dose-Response Curves

- **Date:** 2026-12-20
- **Worker:** `colab-l4` (`NVIDIA L4`, `bf16`, `MUJOCO_GL=egl`)
- **Scale:** `26` cells × `150` rollouts = **`3,900` rollouts** (`1×` nominal reused from `I0_ref` / `150`-subset original)
- **Data & Figure:** [m3_dose_response_summary.json](m3_dose_response_summary.json), [m3_dose_response_curves.png](figs/m3_dose_response_curves.png)
- **Colab Balance after T7:** `361.48` compute units (`Usage rate: 0.00/hr`, `0` active VMs)

> **Critical Interpretation Caveat (Plan D Rule):** All models were trained at **nominal** DoFP sensor noise (`1×`) and **nominal** depth corruption (`edge_dropout=0.35`, glass `type1=0.60, type2=0.20`). M3 therefore measures **test-time robustness** to sensor degradation/OOD shifts, NOT the asymptotic performance of training a new policy at each corruption level.

---

## 1. M3a: Polarization Sensor Noise Multiplier (`[0×, 1×, 2×, 4×, 8×]` nominal)

| Run | Metric | `0×` (noiseless) | `1×` (nominal) | `2×` | `4×` | `8×` | Pattern on `glass` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`act_C3_s0`** (RGB-P) | Overall | `25.3%` | `25.3%` | `24.0%` | `22.0%` | `25.3%` | |
| | **`glass`** | **`30.0%`** | `26.0%` | `20.0%` | **`18.0%`** | `22.0%` | **Degrades `-8 to -12 pp` under high pol noise** |
| **`act_C4_s0`** (RGB-D-P) | Overall | `28.7%` | `34.7%` | `36.7%` | `33.3%` | `34.7%` | |
| | **`glass`** | `26.0%` | `34.0%` | `36.0%` | **`26.0%`** | `28.0%` | **Peaks at `1×–2×`, drops `-6 to -8 pp` at `4×–8×`** |
| **`act_C5_s0`** (ctrl) | Overall | `29.3%` | `32.0%` | `34.7%` | `32.7%` | `35.3%` | |
| | **`glass`** | `32.0%` | `32.0%` | `38.0%` | `34.0%` | `34.0%` | **Completely immune to pol noise** |
| **`smolvla_V3a_s0`** | Overall | `18.7%` | `26.7%` | `20.0%` | `25.3%` | `24.0%` | |
| | **`glass`** | `16.0%` | `32.0%` | `24.0%` | `24.0%` | `26.0%` | OOD dip at `0×`, flat across `2×–8×` |

---

## 2. M3b: Depth Object-Region Dropout Severity (`[0.00, 0.25, 0.50, 0.75, 1.00]`)

| Run | Metric | `0.00` *(OOD: no edge dropout)* | `0.25` | `0.50` | `0.75` | **`1.00` (100% object depth lost)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`act_C2_s0`** (RGB-D) | Overall | `4.0%` | `33.3%` | `34.0%` | `32.0%` | **`24.0%`** |
| | `glass` | `4.0%` | `36.0%` | `36.0%` | `32.0%` | `26.0%` |
| **`act_C4_s0`** (RGB-D-P) | Overall | `10.0%` | `36.7%` | `39.3%` | `38.0%` | **`32.0%` (`+8.0 pp` over C2)** |
| | `glass` | `8.0%` | `34.0%` | `38.0%` | `34.0%` | **`30.0%` (`+4.0 pp` over C2)** |

### Key Takeaways
1. **Glass-specific polarization noise sensitivity in ACT (`C3`, `C4`) vs immunity in `C5`:** Increasing DoFP sensor noise degrades `act_C3_s0` on `glass` monotonically from `30.0%` (`0×`) down to `18.0%` (`4×`) and degrades `act_C4_s0` from `34–36%` (`1×–2×`) to `26–28%` (`4×–8×`), while shuffled-P control `act_C5_s0` is completely unaffected (`32–38%`).
2. **Polarization provides a robustness cushion when object depth is 100% dropped (`s=1.00`):** `act_C4_s0` retains `32.0%` overall (`30.0%` glass) versus `24.0%` overall (`26.0%` glass) for `act_C2_s0` (`+8.0 pp` overall cushion).
3. **Nominal-training OOD shift at `s=0.00`:** Removing both object dropout and edge dropout (`edge_dropout=0.0` vs `0.35` in training) causes an OOD collapse in both `C2` (`4.0%`) and `C4` (`10.0%`), confirming that RGB-D policies rely heavily on the training-time depth validity-mask boundary signature.
