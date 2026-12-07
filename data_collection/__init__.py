"""Data collection package built on `sim.ConveyorEnv`.

Includes:
  1. Wrist-camera RGB-D + segmentation collection (`collect_rgbd.py`, `io_utils.py`).
  2. LeRobot v2.1 grasping demonstration collection (`collect_lerobot.py`):
     - Stage 1: Unified Offline Antipodal Sampling on raw object meshes (`mesh_utils.py`, `antipodal_sampler.py`)
     - Stage 2: Sim-in-the-Loop Verification with Floating Robotiq 2F-85 (`floating_gripper_verifier.py`)
     - Stage 3: Privileged Conveyor Rollout + Visual Domain Randomization (`domain_randomization.py`, `conveyor_rollout.py`)
     - Exporter: LeRobot v2.1 Parquet + synchronized video writer (`parquet_writer.py`, `lerobot_writer.py`)
"""

from data_collection.antipodal_sampler import (
    AntipodalSamplerConfig,
    GraspCandidate,
    sample_antipodal_grasps,
)
from data_collection.collect_lerobot import collect_lerobot_dataset, resolve_target_objects
from data_collection.conveyor_rollout import (
    EpisodeRolloutResult,
    PrivilegedConveyorController,
    RolloutConfig,
)
from data_collection.domain_randomization import (
    VisualDomainRandomizationConfig,
    VisualDomainRandomizer,
)
from data_collection.drive_uploader import (
    DriveUploadConfig,
    add_drive_upload_args,
    build_rclone_command,
    extract_drive_cli_overrides,
    resolve_drive_upload_config,
    upload_to_drive,
    validate_drive_ready,
)
from data_collection.hf_uploader import (
    HFUploadConfig,
    add_hf_upload_args,
    ensure_hf_dataset_card,
    extract_hf_cli_overrides,
    resolve_hf_upload_config,
    upload_to_hf,
    validate_hf_ready,
)
from data_collection.floating_gripper_verifier import (
    FloatingGripperVerifier,
    VerifierConfig,
    build_or_load_grasp_bank,
)
from data_collection.io_utils import (
    Depth16VideoWriter,
    DepthNPZWriter,
    DepthPNGSequenceWriter,
    RGBDEpisodeWriter,
    RGBVideoWriter,
    SEG_BACKGROUND,
    SEG_CONVEYOR,
    SEG_LABEL_SPEC,
    SEG_OBJECT_OFFSET,
    SEG_ROBOT,
    SEG_STATIC,
    Seg16VideoWriter,
    SegNPZWriter,
    SegPNGSequenceWriter,
    colorize_depth,
    colorize_segmentation,
    depth_meters_to_uint16,
    load_depth_mkv,
    load_episode,
    load_rgb_mp4,
    load_seg_mkv,
    rgbd_to_pointcloud,
    strip_gripper_depth,
    uint16_to_depth_meters,
)
from data_collection.lerobot_writer import (
    LeRobotDatasetWriter,
    encode_rgb_video,
    probe_video_info,
    write_preview_inspection,
)
from data_collection.mesh_utils import (
    RawMesh,
    extract_env_object_meshes,
    load_obj_mesh,
    primitive_to_mesh,
)
from data_collection.parquet_writer import read_parquet_columns, write_parquet

__all__ = [
    # Existing RGB-D + segmentation API
    "Depth16VideoWriter",
    "DepthNPZWriter",
    "DepthPNGSequenceWriter",
    "RGBDEpisodeWriter",
    "RGBVideoWriter",
    "SEG_BACKGROUND",
    "SEG_CONVEYOR",
    "SEG_LABEL_SPEC",
    "SEG_OBJECT_OFFSET",
    "SEG_ROBOT",
    "SEG_STATIC",
    "Seg16VideoWriter",
    "SegNPZWriter",
    "SegPNGSequenceWriter",
    "colorize_depth",
    "colorize_segmentation",
    "depth_meters_to_uint16",
    "load_depth_mkv",
    "load_episode",
    "load_rgb_mp4",
    "load_seg_mkv",
    "rgbd_to_pointcloud",
    "strip_gripper_depth",
    "uint16_to_depth_meters",
    # LeRobot v2.1 grasping pipeline API
    "AntipodalSamplerConfig",
    "EpisodeRolloutResult",
    "FloatingGripperVerifier",
    "GraspCandidate",
    "LeRobotDatasetWriter",
    "PrivilegedConveyorController",
    "RawMesh",
    "RolloutConfig",
    "VerifierConfig",
    "VisualDomainRandomizationConfig",
    "VisualDomainRandomizer",
    "DriveUploadConfig",
    "add_drive_upload_args",
    "build_rclone_command",
    "extract_drive_cli_overrides",
    "resolve_drive_upload_config",
    "upload_to_drive",
    "validate_drive_ready",
    "HFUploadConfig",
    "add_hf_upload_args",
    "ensure_hf_dataset_card",
    "extract_hf_cli_overrides",
    "resolve_hf_upload_config",
    "upload_to_hf",
    "validate_hf_ready",
    "build_or_load_grasp_bank",
    "collect_lerobot_dataset",
    "resolve_target_objects",
    "encode_rgb_video",
    "extract_env_object_meshes",
    "load_obj_mesh",
    "primitive_to_mesh",
    "probe_video_info",
    "read_parquet_columns",
    "sample_antipodal_grasps",
    "write_parquet",
    "write_preview_inspection",
]
