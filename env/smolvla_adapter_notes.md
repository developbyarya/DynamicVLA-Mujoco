# Plan E — T0 Technical Notes: Installed LeRobot `0.7.0` SmolVLA Internals

- **Date:** 2026-12-22
- **Inspected Package:** `lerobot==0.7.0` (verified directly from installed source files on Colab Python 3.13 runtime; zero assumptions).
- **Files Inspected:**
  - `lerobot/policies/smolvla/configuration_smolvla.py`
  - `lerobot/policies/smolvla/modeling_smolvla.py`
  - `lerobot/policies/smolvla/smolvlm_with_expert.py`
  - `lerobot/policies/smolvla/processor_smolvla.py`
  - `lerobot/policies/factory.py`
  - `lerobot/processor/rename_processor.py`

---

## 1. Preconditions Verified

1. **Frozen `V1` Baseline Config (`config/vla_train.yaml`):**
   - `policy_path: lerobot/smolvla_base`, `batch_size: 32`, `steps: 12500`, `save_freq: 2500`, `chunk_size: 50`, `n_action_steps: 50`, `dtype: bfloat16`, `freeze_vision_encoder: true`, `train_expert_only: true`, `train_state_proj: true`.
   - Optimizer defaults (`SmolVLAConfig`): `AdamW`, `lr=1e-4`, `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=1e-10`, `grad_clip_norm=10.0`.
   - Cosine decay with linear warmup defaults: `warmup_steps=1000`, `decay_steps=30000`, `decay_lr=2.5e-6`.
   - Fixed instruction: `"pick up the object"`.
   - Fixed camera mapping: `wrist_rgb -> camera1`, `polar_rgb -> camera2`, `global_rgb -> camera3`.
2. **Existing `V1` Checkpoint (`A1` baseline):** `drive:mujoco_pol/planc/checkpoints/smolvla_V1_s0_pretrained.tar.zst` (`26.0%` overall: `matte 34% / metal 26% / glass 18%`, `reports/vla/results_s0/smolvla_V1_s0.jsonl`).
3. **Plan D Analysis Code & Baselines:** All Plan D modules (`polgrasp/analysis/interventions.py`, `m1_runner.py`, `m2_physics.py`, `m3_dose_response.py`, `m4_saliency.py`, `m5_probes.py`) and final summary (`reports/xai/summary.md`) verified present.
   - Plan D ImageNet ResNet-18 linear probe baseline on `polar_pol` (`reports/xai/m5_probes_summary.json`):
     - `mean_object_normal_cam`: `test_r2 = +0.115`, `test_cosine_sim = 0.941`
     - `mean_object_depth_m`: `test_r2 = +0.372`
     - `material_class`: `test_accuracy = 0.725`, `test_macro_f1 = 0.725`
4. **Colab Unit Balance:** **`361.26` compute units** (`0` active assignments, `0.00/hr`, L4 burn rate `2.73 units/hr`).

---

## 2. Exact SmolVLA Prefix, Vision, Attention & Preprocessor Internals

### A. Prefix Embedding (`VLAFlowMatching.embed_prefix`, `modeling_smolvla.py:606-698`)
- **VLM Prefix Hidden Size:** `self.model.vlm_with_expert.config.text_config.hidden_size` (`960` for `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`; always read dynamically from `vlm_with_expert.config.text_config.hidden_size`).
- **Action Expert Hidden Size:** `self.model.vlm_with_expert.expert_hidden_size` (`int(960 * 0.75) = 720`).
- **Prefix Token Sequence & `att_masks`:**
  1. For each present camera in `self.config.image_features` (`camera1`, `camera2`, `camera3`):
     - `prepare_images()` converts `[0, 1]` → resized/padded `(512, 512)` → `[-1, 1]` via `img * 2.0 - 1.0`.
     - `vlm_with_expert.embed_image(img)` runs SigLIP `vision_model` + `connector` (`pixel_shuffle`) → `(B, 64, 960)` tokens per camera (`192` image tokens total for 3 cameras).
     - Scaled by `sqrt(hidden_size)` (`sqrt(960)`), `pad_masks = True`, `att_masks = 0`.
  2. Language tokens (`embed_language_tokens(lang_tokens) * sqrt(960)`): `pad_masks = lang_masks`, `att_masks = 0`.
  3. State token (`state_proj(state)` → `(B, 1, 960)`): `pad_masks = True`, **`att_masks = 1`** (block-causal boundary via `make_att_2d_masks(pad_masks, att_masks)` so image/language tokens do NOT attend to state or actions, while state and actions attend to all prefix tokens).
- **Exact Insertion Point for `PolAdapter` (16 tokens):**
  - Append the 16 polarization tokens (`(B, 16, hidden_size)`, scaled consistently with image tokens and multiplied by `torch.tanh(gate)`) into the prefix **with `att_masks = 0`** right after the image+language tokens (immediately before `state_emb`), so they share the **exact same attention block (`0`) as image tokens** and the action expert attends to them through the existing prefix KV cache / cross-attention layers (`SmolVLMWithExpertModel.forward` & `forward_cross_attn_layer`).
  - **Zero-gate exact equivalence (`gate == 0`):** Because `SmolVLMWithExpertModel.eager_attention_forward` runs softmax over all unmasked (`pad_mask == True`) prefix keys, appending 16 zero vectors with `pad_mask == True` would dilute softmax denominators by `16 * exp(0)` and shift `state`/`suffix` RoPE `position_ids` by `+16`. Therefore:
    - When `not torch.is_grad_enabled()` and `gate == 0` (exact zero at inference / unit test 1), the 16 tokens are omitted from the prefix, guaranteeing **bit-for-bit exact equality with `V1`** (`max_abs_diff == 0.0`).
    - During training (`torch.is_grad_enabled() == True`), the 16 tokens are always appended (`pad_mask = True`) so `gate` receives non-zero gradient on step 1 (`d(tanh(0))/d(gate) = 1.0`), immediately opens, and passes full gradients to the CNN stem whenever `gate != 0`.

### B. Freezing Semantics (`SmolVLMWithExpertModel.set_requires_grad` & `.train()`, `smolvlm_with_expert.py:1020-1069`)
- With `freeze_vision_encoder=True` and `train_expert_only=True`:
  - `self.vlm` (including SigLIP `vision_model`, `connector`, and `text_model`) has `requires_grad = False` and is forced into `.eval()` inside `.train()`!
  - Only `self.lm_expert`, `self.state_proj`, `self.action_in_proj`, `self.action_out_proj`, `self.action_time_mlp_{in,out}`, **and our `PolAdapter` (`stem`, `proj`, `pos_emb`, `type_emb`, `gate`, `aux_head`)** are trainable.
  - Because `self.vlm` is frozen (`requires_grad=False`) while `inputs_embeds=[prefix_embs, suffix_embs]` passes through the frozen VLM layers during `forward()`, PyTorch autograd **still propagates gradients cleanly through the frozen VLM layers back into `prefix_embs` (i.e. `PolAdapter` and `state_proj`)** without updating any VLM weight! (Verified: no `torch.no_grad()` wraps `self.vlm` inside `SmolVLMWithExpertModel.forward`.)

### C. Preprocessor & Extra Key Plumbing (`processor_smolvla.py:1474-1524`)
- `make_smolvla_pre_post_processors` builds:
  `rename_observations -> add_batch_dim -> NewLineTaskProcessorStep -> TokenizerProcessorStep -> to_device -> normalize`.
- Crucial findings:
  1. **Extra key survival:** Any extra tensor key in the batch (specifically **`observation.pol`**, shape `(B, 3, H, W)` float32 in `[0, 1]`) is untouched by `rename_observations` (not in rename map), gets batched by `add_batch_dim` if 3D, is moved to CUDA by `to_device`, and is untouched by `normalize` (since `observation.pol` is NOT registered in `config.input_features`, preventing `prepare_images()` from sending it to SigLIP!).
  2. **Visual normalization in SmolVLA:** `SmolVLAConfig.normalization_mapping['VISUAL']` is **`NormalizationMode.IDENTITY`** (not `MEAN_STD`). Instead, `prepare_images()` maps `[0, 1] -> [-1, 1]` via `img * 2.0 - 1.0`.
     - Therefore, for **modality dropout (`p_drop = 0.3`)**:
       - On the **SigLIP `camera2` RGB path**: neutral = `0.5` in `[0, 1]` space, which maps to **exact `0.0`** after `prepare_images()`'s `img * 2.0 - 1.0` normalization!
       - On the **adapter path (`observation.pol`)**: `PolAdapter` applies explicit per-channel `(x - mean) / std` using frozen training-split statistics (`meta/stats.json` for `polar_pol` in A3/A4, `polar_rgb` in A2); replacing the adapter's RGB input with `train_mean` maps to **exact `0.0`** after adapter normalization!

### D. Attention Extraction for M6 (`smolvlm_with_expert.py:1389-1438`)
- `SmolVLMWithExpertModel.get_attention_interface()` returns `self.eager_attention_forward`, which computes explicit `probs = softmax(masked_att_weights, dim=-1)`.
- For **M6** (attention share of the action expert going to the 16 polarization tokens vs the 192 SigLIP image tokens), we can wrap `get_attention_interface` temporarily during evaluation with zero edits to LeRobot!

---

## 3. Architectural Decision: Wrapper Subclass + Short Custom Stage B Training Loop

- **Policy Implementation (`polgrasp/adapter/model.py`):** Implement `PolAdapter(nn.Module)` and `SmolVLAPolAdapterPolicy(nn.Module)` wrapping a loaded `SmolVLAPolicy` (`lerobot/smolvla_base`) without modifying installed `lerobot`. Exposes `.forward(...)`, `.predict_action_chunk(...)`, `.select_action(...)`, `.reset()`, and `.save_pretrained()` / `.from_pretrained()` (saving standard LeRobot checkpoint files plus `pol_adapter.pt` and `adapter_config.json`).
- **Why a short custom Stage B training loop (`polgrasp/adapter/train_stage_b.py`) instead of raw `lerobot-train` CLI:**
  1. `lerobot-train` cannot natively inject per-frame sidecar physics targets (`normal`, `depth`, `object_mask`, `material_id`) for the `lambda * L_aux` loss on every 5th frame.
  2. `lerobot-train` does not support dynamic per-sample modality dropout (`p_drop=0.3`) zeroing `camera2` polar RGB while keeping `observation.pol` active.
  3. Custom loop lets us reuse **100% identical** LeRobot `0.7.0` dataset (`LeRobotDataset`), `make_pre_post_processors`, `AdamW`, cosine warmup schedule, `bf16`, `batch_size=32`, `steps=12,500`, `grad_clip_norm=10.0`, while adding a clean parameter group for `PolAdapter` (`adapter_lr=1e-4`) and logging **M6** diagnostics (`gate`, `pol_token_norm`) every 250 steps.
