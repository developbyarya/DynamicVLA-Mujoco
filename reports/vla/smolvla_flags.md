# Plan C T1 — Verified SmolVLA Flags & Installed Policy Inspection

- **Python**: `3.13.18`
- **PyTorch**: `2.14.1+cu130` (CUDA available: `True`)
- **LeRobot**: `0.7.0`
- **`SmolVLAConfig` file**: `/usr/local/lib/python3.13/dist-packages/lerobot/policies/smolvla/configuration_smolvla.py`
- **`SmolVLAPolicy` file**: `/usr/local/lib/python3.13/dist-packages/lerobot/policies/smolvla/modeling_smolvla.py`
- **`SmolVLAPolicy.reset` signature**: `(self)`
- **`SmolVLAPolicy.select_action` signature**: `(self, batch: dict[str, torch.Tensor], *, noise: torch.Tensor | None = None, **kwargs: Unpack[lerobot.policies.pretrained.RTCActionSelectKwargs]) -> torch.Tensor`

## Key Plan C Field Groups

- **Freeze / vision-encoder fields**: `['freeze_vision_encoder', 'pretrained_path', 'pretrained_revision', 'train_expert_only', 'train_state_proj']`
- **Camera / image fields**: `['empty_cameras', 'resize_imgs_with_padding']`
- **Dimension / chunk / step fields**: `['chunk_size', 'max_action_dim', 'max_state_dim', 'n_action_steps', 'n_obs_steps', 'num_steps', 'scheduler_decay_steps', 'scheduler_warmup_steps']`

## All `SmolVLAConfig` Fields & Installed Defaults

| Field | Type | Default |
| --- | --- | --- |
| `n_obs_steps` | `<class 'int'>` | `1` |
| `input_features` | `dict[str, lerobot.configs.types.PolicyFeature] | None` | `{}` |
| `output_features` | `dict[str, lerobot.configs.types.PolicyFeature] | None` | `{}` |
| `device` | `str | None` | `None` |
| `dtype` | `torch.dtype | None` | `None` |
| `use_amp` | `<class 'bool'>` | `False` |
| `use_peft` | `<class 'bool'>` | `False` |
| `push_to_hub` | `<class 'bool'>` | `True` |
| `repo_id` | `str | None` | `None` |
| `private` | `bool | None` | `None` |
| `tags` | `list[str] | None` | `None` |
| `license` | `str | None` | `None` |
| `pretrained_path` | `pathlib._local.Path | None` | `None` |
| `pretrained_revision` | `str | None` | `None` |
| `chunk_size` | `<class 'int'>` | `50` |
| `n_action_steps` | `<class 'int'>` | `50` |
| `normalization_mapping` | `dict[str, lerobot.configs.types.NormalizationMode]` | `{'VISUAL': <NormalizationMode.IDENTITY: 'IDENTITY'>, 'STATE': <NormalizationMode.MEAN_STD: 'MEAN_STD'>, 'ACTION': <NormalizationMode.MEAN_STD: 'MEAN_STD'>}` |
| `max_state_dim` | `<class 'int'>` | `32` |
| `max_action_dim` | `<class 'int'>` | `32` |
| `resize_imgs_with_padding` | `tuple[int, int]` | `(512, 512)` |
| `empty_cameras` | `<class 'int'>` | `0` |
| `adapt_to_pi_aloha` | `<class 'bool'>` | `False` |
| `use_delta_joint_actions_aloha` | `<class 'bool'>` | `False` |
| `tokenizer_max_length` | `<class 'int'>` | `48` |
| `num_steps` | `<class 'int'>` | `10` |
| `use_cache` | `<class 'bool'>` | `True` |
| `freeze_vision_encoder` | `<class 'bool'>` | `True` |
| `train_expert_only` | `<class 'bool'>` | `True` |
| `train_state_proj` | `<class 'bool'>` | `True` |
| `optimizer_lr` | `<class 'float'>` | `0.0001` |
| `optimizer_betas` | `tuple[float, float]` | `(0.9, 0.95)` |
| `optimizer_eps` | `<class 'float'>` | `1e-08` |
| `optimizer_weight_decay` | `<class 'float'>` | `1e-10` |
| `optimizer_grad_clip_norm` | `<class 'float'>` | `10` |
| `optimizer_fused` | `bool | None` | `None` |
| `scheduler_warmup_steps` | `<class 'int'>` | `1000` |
| `scheduler_decay_steps` | `<class 'int'>` | `30000` |
| `scheduler_decay_lr` | `<class 'float'>` | `2.5e-06` |
| `vlm_model_name` | `<class 'str'>` | `'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'` |
| `load_vlm_weights` | `<class 'bool'>` | `False` |
| `add_image_special_tokens` | `<class 'bool'>` | `False` |
| `attention_mode` | `<class 'str'>` | `'cross_attn'` |
| `prefix_length` | `<class 'int'>` | `-1` |
| `pad_language_to` | `<class 'str'>` | `'longest'` |
| `num_expert_layers` | `<class 'int'>` | `-1` |
| `num_vlm_layers` | `<class 'int'>` | `16` |
| `self_attn_every_n_layers` | `<class 'int'>` | `2` |
| `expert_width_multiplier` | `<class 'float'>` | `0.75` |
| `min_period` | `<class 'float'>` | `0.004` |
| `max_period` | `<class 'float'>` | `4.0` |
| `rtc_config` | `lerobot.policies.rtc.configuration_rtc.RTCConfig | None` | `None` |
| `compile_model` | `<class 'bool'>` | `False` |
| `compile_mode` | `<class 'str'>` | `'max-autotune'` |

## Relevant `lerobot-train --help` Lines

```text
                     [--dataset.image_transforms.gpu_chunk_size [int]]
                     [--output_dir [Path]] [--job_name [str]] [--resume bool]
                     [--save_freq int] [--checkpoint_format CheckpointFormat]
                     [--accelerator.fsdp.mixed_precision_policy.param_dtype [dtype]]
                     [--accelerator.fsdp.mixed_precision_policy.reduce_dtype [dtype]]
                     [--accelerator.fsdp.mixed_precision_policy.output_dtype [dtype]]
                     [--trackio.resume [str]] [--trackio.capture_console bool]
                     [--rename_map dict[str,str]]
                        overwritten unless you set `resume` to true. (default:
  --resume bool         Set `resume` to true to resume a previous run. Pass
                        checkpoint is downloaded and resumed from). Note that
  --save_freq int       Checkpoint is saved every `save_freq` training
  --rename_map dict[str,str]
  --dataset.image_transforms.gpu_chunk_size [int]
  --accelerator.fsdp.mixed_precision_policy.param_dtype [dtype]
                        backward and the all-gather. None keeps their dtype.
  --accelerator.fsdp.mixed_precision_policy.reduce_dtype [dtype]
                        torch: `param_dtype` before torch 2.15, the
                        parameters' own dtype (float32 under mixed precision)
  --accelerator.fsdp.mixed_precision_policy.output_dtype [dtype]
                        unit to `param_dtype`. (default: True)
  --trackio.resume [str]
```

