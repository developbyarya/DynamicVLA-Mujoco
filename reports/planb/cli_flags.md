# LeRobot CLI & ACT Inspection (`00_setup`)

- Command inspected: `/usr/local/bin/lerobot-train --help`
- Flags detected: **149**

## Key CLI Flags

```json
{
  "has_resume": true,
  "has_save_freq": true,
  "has_policy_type": true,
  "has_dataset_repo_id": true,
  "has_dataset_root": true,
  "has_dataset_episodes": true,
  "has_output_dir": true,
  "has_seed": true,
  "has_steps": true,
  "has_batch_size": true
}
```

## ACT Vision Backbone & Defaults (`modeling_act.py` / `configuration_act.py`)

```json
{
  "installed": true,
  "modeling_act_file": "/usr/local/lib/python3.13/dist-packages/lerobot/policies/act/modeling_act.py",
  "shares_single_vision_backbone_across_cameras": true,
  "defaults": {
    "chunk_size": 100,
    "n_action_steps": 100,
    "vision_backbone": "resnet18",
    "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
    "optimizer_lr": 1e-05,
    "optimizer_lr_backbone": 1e-05,
    "optimizer_weight_decay": 0.0001
  }
}
```

## Resume State Restoration Check

```json
{
  "checked": true,
  "train_script_file": "/usr/local/lib/python3.13/dist-packages/lerobot/scripts/lerobot_train.py",
  "calls_load_training_state": false,
  "restores_optimizer_and_scheduler": true
}
```

## Raw `lerobot-train --help` (excerpt)

```text
usage: lerobot-train [-h] [--config_path str] [--dataset str]
                     [--dataset.repo_id str] [--dataset.repo_type str]
                     [--dataset.root [str]] [--dataset.episodes [list[int]]]
                     [--dataset.exclude_episodes [list[int]]]
                     [--image_transforms str]
                     [--dataset.image_transforms.enable bool]
                     [--dataset.image_transforms.backend {dataloader,gpu}]
                     [--dataset.image_transforms.gpu_compile bool]
                     [--dataset.image_transforms.gpu_chunk_size [int]]
                     [--dataset.image_transforms.max_num_transforms int]
                     [--dataset.image_transforms.random_order bool]
                     [--dataset.image_transforms.tfs dict[str,ImageTransformConfig]]
                     [--dataset.revision [str]]
                     [--dataset.use_imagenet_stats bool]
                     [--dataset.video_backend str]
                     [--dataset.return_uint8 bool]
                     [--dataset.depth_output_unit str]
                     [--dataset.streaming bool]
                     [--dataset.streaming_episode_pool_size [int]]
                     [--dataset.streaming_sampling_strategy StreamingSamplingStrategy]
                     [--dataset.streaming_prefetch_episodes int]
                     [--dataset.streaming_byte_budget_gb float]
                     [--dataset.streaming_decode_threads int]
                     [--dataset.streaming_decoded_queue_size int]
                     [--dataset.streaming_native_http_connections [int]]
                     [--dataset.streaming_native_http_subranges int]
                     [--dataset.streaming_sidecar_lock_timeout_s float]
                     [--dataset.video_decoder_cache_size [int]]
                     [--dataset.eval_split float] [--env str]
                     [--env.type {envhub,aloha,pusht,gym_manipulator,libero,metaworld,robocasa,vlabench,isaaclab_arena,unitree_g1_mujoco,libero_plus,robocerebra,robotwin,robomme,robolab}]
                     [--policy str]
                     [--policy.type {act,cosmos3_nano,cosmos3_edge,diffusion,dm05,eo1,evo1,fastwam,pi05,fineart_vla,flux3,g05,gaussian_actor,groot,lawam,lingbot_va,lingbot_vla_v2,longwam,molmoact2,multi_task_dit,pi0,pi0_fast,smolvla,tdmpc,vla_jepa,vqbet,wall_oss_05,wall_x,xvla}]
                     [--reward_model str]
                     [--reward_model.type {reward_classifier,robometer,sarm,topreward}]
                     [--output_dir [Path]] [--job_name [str]] [--resume bool]
                     [--seed [int]] [--cudnn_deterministic bool]
                     [--tf32 [bool]] [--num_workers int] [--batch_size int]
                     [--prefetch_factor int] [--persistent_workers bool]
                     [--dataloader_multiprocessing_context [str]]
                     [--steps int] [--env_eval_freq int] [--log_freq int]
                     [--eval_steps int] [--max_eval_samples int]
                     [--tolerance_s float] [--save_checkpoint bool]
                     [--save_freq int] [--checkpoint_format CheckpointFormat]
                     [--use_policy_training_preset bool] [--optimizer str]
                     [--optimizer.type {adam,adamw,sgd,xvla-adamw,multi_adam,molmoact2_adamw}]
                     [--scheduler str]
                     [--scheduler.type {diffuser,vqbet,constant_with_warmup,cosine_annealing_with_warmup,cosine_decay_with_warmup,frozen_warmup_constant,warmup_stable_decay,lawam_cosine_with_min_lr,molmoact2_cosine_with_warmup}]
                     [--parallelism str] [--parallelism.dp_replicate int]
                     [--parallelism.dp_shard int] [--context_parallel str]
                     [--parallelism.context_parallel.ring_degree int]
                     [--parallelism.context_parallel.ulysses_degree int]
                     [--parallelism.cfg_parallel int] [--accelerator str]
                     [--accelerator.mixed_precision str]
                     [--gradient_accumulation str]
                     [--accelerator.gradient_accumulation.steps int]
                     [--accelerator.gradient_accumulation.sync_each_batch bool]
                     [--grad_scaler str]
                     [--accelerator.grad_scaler.init_scale float]
                     [--accelerator.grad_scaler.growth_factor float]
                     [--accelerator.grad_scaler.backoff_factor float]
                     [--accelerator.grad_scaler.growth_interval int]
                     [--fsdp str]
                     [--accelerator.fsdp.reshard_after_forward bool]
                     [--accelerator.fsdp.wrap_modules [list[str]]]
                     [--accelerator.fsdp.min_num_params [int]]
                     [--accelerator.fsdp.cpu_offload bool]
                     [--accelerator.fsdp.ignored_modules [str]]
                     [--mixed_precision_policy str]
                     [--accelerator.fsdp.mixed_precision_policy.param_dtype [dtype]]
                     [--accelerator.fsdp.mixed_precision_policy.reduce_dtype [dtype]]
                     [--accelerator.fsdp.mixed_precision_policy.output_dtype [dtype]]
                     [--accelerator.fsdp.mixed_precision_policy.cast_forward_inputs bool]
                     [--ddp str]
                     [--accelerator.ddp.find_unused_parameters bool]
                     [--accelerator.ddp.gradient_as_bucket_view bool]
                     [--accelerator.ddp.static_graph bool]
                     [--init_process_group str]
                     [--accelerator.init_process_group.backend [str]]
                     [--accelerator.init_process_group.init_method [str]]
                     [--accelerator.init_process_group.timeout [int]]
                     [--compile str] [--accelerator.compile.enabled bool]
                     [--accelerator.compile.backend str]
                     [--accelerator.compile.mode [str]]
                     [--accelera
```
