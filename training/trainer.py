# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os


# --- Environment Variable Setup for Performance and Debugging ---
# Helps with memory fragmentation in PyTorch's memory allocator.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
# Specifies the threading layer for MKL, can prevent hangs in some environments.
os.environ["MKL_THREADING_LAYER"] = "GNU"
# Provides full Hydra stack traces on error for easier debugging.
os.environ["HYDRA_FULL_ERROR"] = "1"
# Enables asynchronous error handling for NCCL, which can prevent hangs.
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

import contextlib
import gc
import json
import logging
import math
import time
from datetime import timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence
from omegaconf import OmegaConf
import wandb
from PIL import Image
import cv2
import os
import sys
import pickle
import open3d as o3d

import torch

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

import torch.distributed as dist
import torch.nn as nn
import torchvision
from torchvision import transforms as TF
from hydra.utils import instantiate
from iopath.common.file_io import g_pathmgr

from train_utils.checkpoint import DDPCheckpointSaver
from train_utils.distributed import get_machine_local_and_dist_rank
from train_utils.freeze import freeze_modules
from train_utils.general import *
from train_utils.logging import setup_logging
from train_utils.normalization import normalize_camera_extrinsics_and_points_batch
from train_utils.optimizer import construct_optimizers

# from distill.hmr2.models.smpl_wrapper import SMPL
# from distill.hmr2.datasets import MixedWebDataset
# from distill.hmr2.utils.renderer import Renderer, cam_crop_to_full
# from distill.hmr2.utils.geometry import rot6d_to_rotmat

sys.path.append('/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR')
# from hmr4d.utils.smplx_utils import make_smplx
# from hmr4d.utils.render_utils import render_color

from densepose.run import render_densepose

from densepose.smplx_openpose import SMPLX as SMPLX
from vggt.dpm.model import VDPM
from vggt.models.vggt import VGGT
from render_pyrd import Renderer

from densepose.smplx_utils import visualize_smplx_overlay, visualize_full, get_smplx_mesh, smplx_params_from145_to184

LIGHT_BLUE=(0.65098039,  0.74117647,  0.85882353)
DEFAULT_MEAN = 255. * np.array([0.485, 0.456, 0.406])
DEFAULT_STD = 255. * np.array([0.229, 0.224, 0.225])

class StrongerStudentModel(torch.nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # Use a stronger backbone (e.g. EfficientNet-B3 or B4)
        self.base = torchvision.models.efficientnet_b4(weights='IMAGENET1K_V1' if pretrained else None)
        self.base.classifier = torch.nn.Identity()  # remove final classification layer

        # Add a deeper projection head
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(1792, 2048),
            torch.nn.LayerNorm(2048),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(2048, 1024),
            torch.nn.LayerNorm(1024),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(1024, 1024)
        )

    def forward(self, x):
        # Optional crop — only keep if needed for your dataset
        x = self.base(x)
        x = self.mlp(x)
        return x

def get_target_shape(self, aspect_ratio):
    """
    Calculate the target shape based on the given aspect ratio.

    Args:
        aspect_ratio: Target aspect ratio

    Returns:
        numpy.ndarray: Target image shape [height, width]
    """
    short_size = int(self.img_size * aspect_ratio)
    small_size = self.patch_size

    # ensure the input shape is friendly to vision transformer
    if short_size % small_size != 0:
        short_size = (short_size // small_size) * small_size

    image_shape = np.array([short_size, self.img_size])
    return image_shape

def normalize_images(img_patch, IMAGE_MEAN = [0.485, 0.456, 0.406], IMAGE_STD = [0.229, 0.224, 0.225]):
    batch_size, img_channels, img_height, img_width = img_patch.shape
    img_size = np.array([img_height, img_width])
    # apply normalization
    for i in range(batch_size):
        for n_c in range(min(img_channels, 3)):
            # img_patch[i, n_c, :, :] = np.clip(img_patch[i, n_c, :, :] * color_scale[n_c], 0, 255)
            if IMAGE_MEAN is not None and IMAGE_STD is not None:
                img_patch[i, n_c, :, :] = (img_patch[i, n_c, :, :] / 255.0 - IMAGE_MEAN[n_c]) / IMAGE_STD[n_c]
    return img_patch

def to_vggt_format(input_images, mode="crop"):
    """
    A quick start function to preprocess images for model input.
    This assumes the images should have the same shape for easier batching, but our model can also work well with different shapes.

    Args:
        input_images (list): List of input image files
        mode (str, optional): Preprocessing mode, either "crop" or "pad".
                             - "crop" (default): Sets width to 518px and center crops height if needed.
                             - "pad": Preserves all pixels by making the largest dimension 518px
                               and padding the smaller dimension to reach a square shape.

    Returns:
        torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W)

    Raises:
        ValueError: If the input list is empty or if mode is invalid

    Notes:
        - Images with different dimensions will be padded with white (value=1.0)
        - A warning is printed when images have different shapes
        - When mode="crop": The function ensures width=518px while maintaining aspect ratio
          and height is center-cropped if larger than 518px
        - When mode="pad": The function ensures the largest dimension is 518px while maintaining aspect ratio
          and the smaller dimension is padded to reach a square shape (518x518)
        - Dimensions are adjusted to be divisible by 14 for compatibility with model requirements
    """
    # [48, 3, 256, 256]
    # Check for empty list
    if input_images.shape[0] == 0:
        raise ValueError("At least 1 image is required")

    # Validate mode
    if mode not in ["crop", "pad"]:
        raise ValueError("Mode must be either 'crop' or 'pad'")

    images = []
    shapes = set()
    to_tensor = TF.ToTensor()
    target_size = 518

    # First process all images and collect their shapes
    for i in range(input_images.shape[0]):
        img = input_images[i].permute(1, 2, 0)
        img = img.clamp(0, 255).byte()
        
        img = Image.fromarray(img.cpu().numpy())
        width, height = img.size

        if mode == "pad":
            # Make the largest dimension 518px while maintaining aspect ratio
            if width >= height:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14  # Make divisible by 14
            else:
                new_height = target_size
                new_width = round(width * (new_height / height) / 14) * 14  # Make divisible by 14
        else:  # mode == "crop"
            # Original behavior: set width to 518px
            new_width = target_size
            # Calculate height maintaining aspect ratio, divisible by 14
            new_height = round(height * (new_width / width) / 14) * 14

        # Resize with new dimensions (width, height)
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        img = to_tensor(img)  # Convert to tensor (0, 1)

        # Center crop height if it's larger than 518 (only in crop mode)
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            img = img[:, start_y : start_y + target_size, :]

        # For pad mode, pad to make a square of target_size x target_size
        if mode == "pad":
            h_padding = target_size - img.shape[1]
            w_padding = target_size - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                # Pad with white (value=1.0)
                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )

        shapes.add((img.shape[1], img.shape[2]))
        images.append(img)

    # Check if we have different shapes
    # In theory our model can also work well with different shapes
    if len(shapes) > 1:
        print(f"Warning: Found images with different shapes: {shapes}")
        # Find maximum dimensions
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)

        # Pad images if necessary
        padded_images = []
        for img in images:
            h_padding = max_height - img.shape[1]
            w_padding = max_width - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )
            padded_images.append(img)
        images = padded_images

    images = torch.stack(images)  # concatenate images

    # Ensure correct shape when single image
    if input_images.shape[0] == 1:
        # Verify shape is (1, C, H, W)
        if images.dim() == 3:
            images = images.unsqueeze(0)
    return images.unsqueeze(1)

import torch.nn.functional as F

def rot6d_to_rotmat(x):
    """
    Converts 6D rotation representation to a 3x3 rotation matrix.
    x: (..., 6)
    returns: (..., 3, 3)
    """
    x = x.view(*x.shape[:-1], 3, 2)  # (..., 3, 2)

    b1 = F.normalize(x[..., :, 0], dim=-1)  # (..., 3)
    b2 = x[..., :, 1]

    # Make b2 orthogonal to b1
    b2 = b2 - (b1 * b2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)

    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack((b1, b2, b3), dim=-1)  # (..., 3, 3)

def rotmat_to_axis_angle(rotmat):
    """
    rotmat: (..., 3, 3)
    return: (..., 3) axis-angle
    """
    # Use torch.symeig? No: unstable.
    # Use rotation matrix → axis-angle closed form

    # Compute rotation angle
    cos = (torch.diagonal(rotmat, dim1=-2, dim2=-1).sum(-1) - 1) / 2
    cos = cos.clamp(-1 + 1e-6, 1 - 1e-6)
    angle = torch.acos(cos)

    # Compute rotation axis
    rx = rotmat[..., 2, 1] - rotmat[..., 1, 2]
    ry = rotmat[..., 0, 2] - rotmat[..., 2, 0]
    rz = rotmat[..., 1, 0] - rotmat[..., 0, 1]
    axis = torch.stack([rx, ry, rz], dim=-1)

    axis = F.normalize(axis, dim=-1)

    return axis * angle.unsqueeze(-1)

def rot6d_to_axis_angle(x):
    """
    x: (..., 6)
    return: (..., 3) axis-angle
    """
    rotmat = rot6d_to_rotmat(x)        # (..., 3, 3)
    aa = rotmat_to_axis_angle(rotmat)  # (..., 3)
    return aa


def save_pcl(filename, point_map, images):
    # use open3d
    pcd = o3d.geometry.PointCloud()
    # point_map: torch.Size([4, 518, 518, 3])
    points = point_map.reshape(-1, 3)
    colors = images.reshape(-1, 3)
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(filename, pcd)


def render_point_map(
    point_map: np.ndarray,
    color: np.ndarray,
    intrinsic: np.ndarray,
    camera_pos=np.array([0.0, 0.0, 0.0], dtype=np.float32),
):
    """
    Render a colored point map into an image using a pinhole camera.

    Args:
        point_map: (H, W, 3) world coordinates
        color:     (H, W, 3) RGB colors
        intrinsic: (3, 3) camera intrinsics
        camera_pos:(3,) camera position in world coords

    Returns:
        image: (H, W, 3) rendered image
    """

    H, W, _ = point_map.shape

    # -----------------------------
    # 1. Camera extrinsics (look-at)
    # -----------------------------
    points = point_map.reshape(-1, 3)
    colors = color.reshape(-1, 3)
    color = color[:, ::-1]  # convert RGB to BGR for OpenCV

    look_at = points.mean(axis=0)

    forward = look_at - camera_pos
    forward /= np.linalg.norm(forward)

    forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    up = np.array([0.0, -1.0, 0.0], dtype=np.float32)

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    up = np.cross(right, forward)

    # World → Camera rotation
    R = np.stack([right, up, forward], axis=0)  # (3,3)
    t = -R @ camera_pos

    # -----------------------------
    # 2. Transform points to camera
    # -----------------------------
    cam_pts = (R @ points.T).T + t  # (N,3)

    z = cam_pts[:, 2]
    valid = z > 1e-6
    cam_pts = cam_pts[valid]
    colors = colors[valid]
    z = z[valid]

    # -----------------------------
    # 3. Project to image plane
    # -----------------------------
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    u = (cam_pts[:, 0] * fx / z + cx).astype(np.int32)
    v = (cam_pts[:, 1] * fy / z + cy).astype(np.int32)

    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, colors = u[inside], v[inside], z[inside], colors[inside]

    # -----------------------------
    # 4. Z-buffer rendering
    # -----------------------------
    image = np.zeros((H, W, 3), dtype=np.float32)
    depth = np.full((H, W), np.inf, dtype=np.float32)

    for ui, vi, zi, ci in zip(u, v, z, colors):
        if zi < depth[vi, ui]:
            depth[vi, ui] = zi
            image[vi, ui] = ci
    # flip image
    image = np.flip(image, axis=0)
    return np.clip(image, 0, 255).astype(np.uint8)


class Trainer:
    """
    A generic trainer for DDP training. This should naturally support multi-node training.

    This class orchestrates the entire training and validation process, including:
    - Setting up the distributed environment (DDP).
    - Initializing the model, optimizers, loss functions, and data loaders.
    - Handling checkpointing for resuming training.
    - Executing the main training and validation loops.
    - Logging metrics and visualizations to TensorBoard.
    """

    EPSILON = 1e-8

    def __init__(
        self,
        *,
        exp_name: str,
        data: Dict[str, Any],
        model: Dict[str, Any],
        logging: Dict[str, Any],
        checkpoint: Dict[str, Any],
        max_epochs: int,
        mode: str = "train",
        device: str = "cuda",
        seed_value: int = 123,
        val_epoch_freq: int = 1,
        distributed: Dict[str, bool] = None,
        cuda: Dict[str, bool] = None,
        limit_train_batches: Optional[int] = None,
        limit_val_batches: Optional[int] = None,
        optim: Optional[Dict[str, Any]] = None,
        loss: Optional[Dict[str, Any]] = None,
        env_variables: Optional[Dict[str, Any]] = None,
        accum_steps: int = 1,
        model_folder: str = "/mnt/kostas-graid/datasets/boaoshi/BEDLAM/data_processing/bedlam_data/body_models/smplx_neutral_head/models_lockedhead/smplx",
        densepose_rgb_path: str = "densepose/smplx_densepose.npz",
        enable_mask_encoder: bool = False,
        **kwargs,
    ):
        """
        Initializes the Trainer.

        Args:
            data: Hydra config for datasets and dataloaders.
            model: Hydra config for the model.
            logging: Hydra config for logging (TensorBoard, log frequencies).
            checkpoint: Hydra config for checkpointing.
            max_epochs: Total number of epochs to train.
            mode: "train" for training and validation, "val" for validation only.
            device: "cuda" or "cpu".
            seed_value: A random seed for reproducibility.
            val_epoch_freq: Frequency (in epochs) to run validation.
            distributed: Hydra config for DDP settings.
            cuda: Hydra config for CUDA-specific settings (e.g., cuDNN).
            limit_train_batches: Limit the number of training batches per epoch (for debugging).
            limit_val_batches: Limit the number of validation batches per epoch (for debugging).
            optim: Hydra config for optimizers and schedulers.
            loss: Hydra config for the loss function.
            env_variables: Dictionary of environment variables to set.
            accum_steps: Number of steps to accumulate gradients before an optimizer step.
        """
        
        self._setup_env_variables(env_variables)
        self._setup_timers()

        self.exp_name = exp_name

        # Store Hydra configurations
        self.data_conf = data
        self.model_conf = model
        self.loss_conf = loss
        self.logging_conf = logging
        self.checkpoint_conf = checkpoint
        self.optim_conf = optim

        # Store hyperparameters
        self.accum_steps = accum_steps
        self.max_epochs = max_epochs
        self.mode = mode
        self.val_epoch_freq = val_epoch_freq
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.seed_value = seed_value
        
        # 'where' tracks training progress from 0.0 to 1.0 for schedulers
        self.where = 0.0

        self._setup_device(device)
        self._setup_torch_dist_and_backend(cuda, distributed)

        # Setup logging directory and configure logger
        safe_makedirs(self.logging_conf.log_dir)
        setup_logging(
            __name__,
            output_dir=self.logging_conf.log_dir,
            rank=self.rank,
            log_level_primary=self.logging_conf.log_level_primary,
            log_level_secondary=self.logging_conf.log_level_secondary,
            all_ranks=self.logging_conf.all_ranks,
        )
        set_seeds(seed_value, self.max_epochs, self.distributed_rank)

        assert is_dist_avail_and_initialized(), "Torch distributed needs to be initialized before calling the trainer."

        # Instantiate components (model, loss, etc.)
        self._setup_components()
        self._setup_dataloaders()
        
        smplx_model_male = SMPLX(model_folder, gender='male', ext='npz', num_betas=16, flat_hand_mean=True, use_pca=False).to(self.device)
        smplx_model_female = SMPLX(model_folder, gender='female', ext='npz', num_betas=16, flat_hand_mean=True, use_pca=False).to(self.device)
        smplx_model_neutral = SMPLX(model_folder, gender='neutral', ext='npz', flat_hand_mean=True, num_betas=16, use_pca=False).to(self.device)
        
        self.smplx_models = {'model_male': smplx_model_male, 'model_female': smplx_model_female, 'model_neutral': smplx_model_neutral}

        self.densepose_rgb_path = densepose_rgb_path
        # with open(self.densepose_rgb_path,'rb') as f:
        #     smplx_color_data = pickle.load(f, encoding='latin1')
        smplx_color_data = np.load(self.densepose_rgb_path, allow_pickle=True)
        self.global_densepose_rgb = smplx_color_data["colors"]

        # Move model to the correct device
        self.model.to(self.device)
        self.time_elapsed_meter = DurationMeter("Time Elapsed", self.device, ":.4f")

        # Construct optimizers (after moving model to device)
        if self.mode != "val":
            self.optims = construct_optimizers(self.model, self.optim_conf)

        # Load checkpoint if available or specified
        if self.checkpoint_conf.resume_checkpoint_path is not None:
            self._load_resuming_checkpoint(self.checkpoint_conf.resume_checkpoint_path)
        else:
            ckpt_path = get_resume_checkpoint(self.checkpoint_conf.save_dir)
            if ckpt_path is not None:
                self._load_resuming_checkpoint(ckpt_path)

        # Wrap the model with DDP
        self._setup_ddp_distributed_training(distributed, device)
        
        if self.rank == 0:
            wandb.init(
                project="VGGT-HMR-B200",
                name=self.exp_name, 
                resume=False
            )
        
        # Barrier to ensure all processes are synchronized before starting
        dist.barrier()
    
    def _setup_timers(self):
        """Initializes timers for tracking total elapsed time."""
        self.start_time = time.time()
        self.ckpt_time_elapsed = 0

    def _setup_env_variables(self, env_variables_conf: Optional[Dict[str, Any]]) -> None:
        """Sets environment variables from the configuration."""
        if env_variables_conf:
            for variable_name, value in env_variables_conf.items():
                os.environ[variable_name] = value
        logging.info(f"Environment:\n{json.dumps(dict(os.environ), sort_keys=True, indent=2)}")

    def _setup_torch_dist_and_backend(self, cuda_conf: Dict, distributed_conf: Dict) -> None:
        """Initializes the distributed process group and configures PyTorch backends."""
        if torch.cuda.is_available():
            # Configure CUDA backend settings for performance
            torch.backends.cudnn.deterministic = cuda_conf.cudnn_deterministic
            torch.backends.cudnn.benchmark = cuda_conf.cudnn_benchmark
            torch.backends.cuda.matmul.allow_tf32 = cuda_conf.allow_tf32
            torch.backends.cudnn.allow_tf32 = cuda_conf.allow_tf32

        # Initialize the DDP process group
        dist.init_process_group(
            backend=distributed_conf.backend,
            timeout=timedelta(minutes=distributed_conf.timeout_mins)
        )
        self.rank = dist.get_rank()

    def _load_resuming_checkpoint(self, ckpt_path: str):
        """Loads a checkpoint from the given path to resume training."""
        logging.info(f"Resuming training from {ckpt_path} (rank {self.rank})")

        with g_pathmgr.open(ckpt_path, "rb") as f:
            checkpoint = torch.load(f, map_location="cpu")
        # Load model state
        model_state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        missing, unexpected = self.model.load_state_dict(
            model_state_dict, strict=self.checkpoint_conf.strict
        )
        if self.rank == 0:
            logging.info(f"Model state loaded. Missing keys: {missing or 'None'}. Unexpected keys: {unexpected or 'None'}.")

        # Load optimizer state if available and in training mode
        # if "optimizer" in checkpoint:
        #     logging.info(f"Loading optimizer state dict (rank {self.rank})")
        #     print(checkpoint["optimizer"])
        #     self.optims.optimizer.load_state_dict(checkpoint["optimizer"])

        # Load training progress
        if "prev_epoch" in checkpoint:
            self.epoch = checkpoint["prev_epoch"]
        self.steps = checkpoint["steps"] if "steps" in checkpoint else {"train": 0, "val": 0}
        self.ckpt_time_elapsed = checkpoint.get("time_elapsed", 0)

        # Load AMP scaler state if available
        if self.optim_conf.amp.enabled and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])

    def _setup_device(self, device: str):
        """Sets up the device for training (CPU or CUDA)."""
        self.local_rank, self.distributed_rank = get_machine_local_and_dist_rank()
        if device == "cuda":
            self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.local_rank)
        elif device == "cpu":
            self.device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported device: {device}")

    def _setup_components(self):
        """Initializes all core training components using Hydra configs."""
        logging.info("Setting up components: Model, Loss, Logger, etc.")
        self.epoch = 0
        self.steps = {'train': 0, 'val': 0}

        # Instantiate components from configs
        self.tb_writer = instantiate(self.logging_conf.tensorboard_writer, _recursive_=False)
        self.model = instantiate(self.model_conf, _recursive_=False)
        self.loss = instantiate(self.loss_conf, _recursive_=False)
        self.gradient_clipper = instantiate(self.optim_conf.gradient_clip)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.optim_conf.amp.enabled)

        # Freeze specified model parameters if any
        if getattr(self.optim_conf, "frozen_module_names", None):
            logging.info(
                f"[Start] Freezing modules: {self.optim_conf.frozen_module_names} on rank {self.distributed_rank}"
            )
            self.model = freeze_modules(
                self.model,
                patterns=self.optim_conf.frozen_module_names,
            )
            logging.info(
                f"[Done] Freezing modules: {self.optim_conf.frozen_module_names} on rank {self.distributed_rank}"
            )

        # Log model summary on rank 0
        if self.rank == 0:
            model_summary_path = os.path.join(self.logging_conf.log_dir, "model.txt")
            model_summary(self.model, log_file=model_summary_path)
            logging.info(f"Model summary saved to {model_summary_path}")

        logging.info("Successfully initialized training components.")

    def _setup_dataloaders(self):
        """Initializes train and validation datasets and dataloaders."""
        self.train_dataset = None
        self.val_dataset = None

        if self.mode in ["train", "val"]:
            print("load validation dataset")
            self.val_dataset = instantiate(
                self.data_conf.get('val', None), _recursive_=False
            )
            if self.val_dataset is not None:
                self.val_dataset.seed = self.seed_value
        if self.mode in ["train"]:
            print("load training dataset")
            self.train_dataset = instantiate(self.data_conf.train, _recursive_=False)
            self.train_dataset.seed = self.seed_value

    def _setup_ddp_distributed_training(self, distributed_conf: Dict, device: str):
        """Wraps the model with DistributedDataParallel (DDP)."""
        assert isinstance(self.model, torch.nn.Module)

        ddp_options = dict(
            find_unused_parameters=distributed_conf.find_unused_parameters,
            gradient_as_bucket_view=distributed_conf.gradient_as_bucket_view,
            bucket_cap_mb=distributed_conf.bucket_cap_mb,
            broadcast_buffers=distributed_conf.broadcast_buffers,
        )

        self.model = nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[self.local_rank] if device == "cuda" else [],
            **ddp_options,
        )

    def save_checkpoint(self, epoch: int, checkpoint_names: Optional[List[str]] = None):
        """
        Saves a training checkpoint.

        Args:
            epoch: The current epoch number.
            checkpoint_names: A list of names for the checkpoint file (e.g., "checkpoint_latest").
                              If None, saves "checkpoint" and "checkpoint_{epoch}" on frequency.
        """
        checkpoint_folder = self.checkpoint_conf.save_dir
        safe_makedirs(checkpoint_folder)
        if checkpoint_names is None:
            checkpoint_names = ["checkpoint"]
            if (
                self.checkpoint_conf.save_freq > 0
                and int(epoch) % self.checkpoint_conf.save_freq == 0
                and (int(epoch) > 0 or self.checkpoint_conf.save_freq == 1)
            ):
                checkpoint_names.append(f"checkpoint_{int(epoch)}")

        checkpoint_content = {
            "prev_epoch": epoch,
            "steps": self.steps,
            "time_elapsed": self.time_elapsed_meter.val,
            "optimizer": [optim.optimizer.state_dict() for optim in self.optims],
        }
        
        if len(self.optims) == 1:
            checkpoint_content["optimizer"] = checkpoint_content["optimizer"][0]
        if self.optim_conf.amp.enabled:
            checkpoint_content["scaler"] = self.scaler.state_dict()

        # Save the checkpoint for DDP only
        saver = DDPCheckpointSaver(
            checkpoint_folder,
            checkpoint_names=checkpoint_names,
            rank=self.distributed_rank,
            epoch=epoch,
        )

        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            model = self.model.module

        saver.save_checkpoint(
            model=model,
            ema_models = None,
            skip_saving_parameters=[],
            **checkpoint_content,
        )




    def _get_scalar_log_keys(self, phase: str) -> List[str]:
        """Retrieves keys for scalar values to be logged for a given phase."""
        if self.logging_conf.scalar_keys_to_log:
            return self.logging_conf.scalar_keys_to_log[phase].keys_to_log
        return []

    def run(self):
        """Main entry point to start the training or validation process."""
        assert self.mode in ["train", "val"], f"Invalid mode: {self.mode}"
        if self.mode == "train":
            self.run_train()
            # # Optionally run a final validation after all training is done
            self.run_val()
            # self.run_train_distill()
        elif self.mode == "val":

            print("start eval!!!!!")
            self.run_val()
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

    def run_train(self):
        """Runs the main training loop over all epochs."""
        while self.epoch < self.max_epochs:
            set_seeds(self.seed_value + self.epoch * 100, self.max_epochs, self.distributed_rank)
            
            dataloader = self.train_dataset.get_loader(epoch=int(self.epoch + self.distributed_rank))
            self.train_epoch(dataloader)
            
            # Save checkpoint after each training epoch
            if self.epoch % self.checkpoint_conf.save_freq == 0 and self.epoch > 0:
                self.save_checkpoint(self.epoch)

            # Clean up memory
            del dataloader
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # Run validation at the specified frequency
            # Skips validation after the last training epoch, as it can be run separately.
            if self.epoch % self.val_epoch_freq == 0 and self.epoch < self.max_epochs - 1:
                self.run_val()
            
            self.epoch += 1
        
        self.epoch -= 1

    def run_val(self):
        """Runs a full validation epoch if a validation dataset is available."""
        if not self.val_dataset:
            logging.info("No validation dataset configured. Skipping validation.")
            return

        dataloader = self.val_dataset.get_loader(epoch=int(self.epoch + self.distributed_rank))
        self.val_epoch(dataloader)
        
        del dataloader
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


    @torch.no_grad()
    def val_epoch(self, val_loader):
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        data_times = []
        phase = 'val'
        
        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {
            name: AverageMeter(name, self.device, ":.4f") for name in loss_names
        }
        
        progress = ProgressMeter(
            num_batches=len(val_loader),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Val Epoch: [{}]".format(self.epoch),
        )

        self.model.eval()
        end = time.time()

        iters_per_epoch = len(val_loader)
        limit_val_batches = (
            iters_per_epoch
            if self.limit_val_batches is None
            else self.limit_val_batches
        )

        for data_iter, batch in enumerate(val_loader):
            if data_iter > limit_val_batches:
                break
            
            # measure data loading time
            data_time.update(time.time() - end)
            data_times.append(data_time.val)

            with torch.cuda.amp.autocast(enabled=False):
                if self.model_conf.cfg.enable_densepose == True:
                    batch = self._process_batch_smplx_data(batch)
                batch = self._process_batch(batch)
            batch = copy_data_to_device(batch, self.device, non_blocking=True)

            amp_type = self.optim_conf.amp.amp_dtype
            assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
            if amp_type == "bfloat16":
                amp_type = torch.bfloat16
            else:
                amp_type = torch.float16
            
            # compute output
            with torch.no_grad():
                with torch.cuda.amp.autocast(
                    enabled=self.optim_conf.amp.enabled,
                    dtype=amp_type,
                ):
                    val_loss_dict = self._step(
                        batch, self.model, phase, loss_meters
                    )

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            self.time_elapsed_meter.update(
                time.time() - self.start_time + self.ckpt_time_elapsed
            )

            if torch.cuda.is_available():
                mem.update(torch.cuda.max_memory_allocated() // 1e9)

            if data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)


        return True

    def train_epoch(self, train_loader):        
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        data_times = []
        phase = 'train'
        
        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {
            name: AverageMeter(name, self.device, ":.4f") for name in loss_names
        }
        
        for config in self.gradient_clipper.configs: 
            param_names = ",".join(config['module_names'])
            loss_meters[f"Grad/{param_names}"] = AverageMeter(f"Grad/{param_names}", self.device, ":.4f")


        progress = ProgressMeter(
            num_batches=len(train_loader),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Train Epoch: [{}]".format(self.epoch),
        )

        self.model.train()
        end = time.time()

        iters_per_epoch = len(train_loader)
        limit_train_batches = (
            iters_per_epoch
            if self.limit_train_batches is None
            else self.limit_train_batches
        )
        
        if self.gradient_clipper is not None:
            # setup gradient clipping at the beginning of training
            self.gradient_clipper.setup_clipping(self.model)
        for data_iter, batch in enumerate(train_loader):
            if data_iter > limit_train_batches:
                break
            # measure data loading time
            data_time.update(time.time() - end)
            data_times.append(data_time.val)

            # batch = copy_data_to_device(batch, self.device, non_blocking=True)
            # batch = copy_data_to_device(batch, 'cpu', non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=False):
                if self.model_conf.cfg.enable_densepose == True:
                    batch = self._process_batch_smplx_data(batch)
                batch = self._process_batch(batch)
            batch = copy_data_to_device(batch, self.device, non_blocking=True)
            accum_steps = self.accum_steps

            if accum_steps==1:
                chunked_batches = [batch]
            else:
                chunked_batches = chunk_batch_for_accum_steps(batch, accum_steps)
            # print("start run steps on batch chunks")
            self._run_steps_on_batch_chunks(
                chunked_batches, phase, loss_meters
            )
            # print("finish run steps on batch chunks")

            # compute gradient and do SGD step
            assert data_iter <= limit_train_batches  # allow for off by one errors
            exact_epoch = self.epoch + float(data_iter) / limit_train_batches
            self.where = float(exact_epoch) / self.max_epochs
            
            assert self.where <= 1 + self.EPSILON
            if self.where < 1.0:
                for optim in self.optims:
                    optim.step_schedulers(self.where)
            else:
                logging.warning(
                    f"Skipping scheduler update since the training is at the end, i.e, {self.where} of [0,1]."
                )
            
            # Log schedulers
            if self.steps[phase] % self.logging_conf.log_freq == 0:
                for i, optim in enumerate(self.optims):
                    for j, param_group in enumerate(optim.optimizer.param_groups):
                        for option in optim.schedulers[j]:
                            optim_prefix = (
                                f"{i}_"
                                if len(self.optims) > 1
                                else (
                                    "" + f"{j}_"
                                    if len(optim.optimizer.param_groups) > 1
                                    else ""
                                )
                            )
                            self.tb_writer.log(
                                os.path.join("Optim", f"{optim_prefix}", option),
                                param_group[option],
                                self.steps[phase],
                            )
                self.tb_writer.log(
                    os.path.join("Optim", "where"),
                    self.where,
                    self.steps[phase],
                )

            # Clipping gradients and detecting diverging gradients
            if self.gradient_clipper is not None:
                for optim in self.optims:
                    self.scaler.unscale_(optim.optimizer)

                grad_norm_dict = self.gradient_clipper(model=self.model)

                for key, grad_norm in grad_norm_dict.items():
                    loss_meters[f"Grad/{key}"].update(grad_norm)

            # Optimizer step
            for optim in self.optims:   
                self.scaler.step(optim.optimizer)
            self.scaler.update()

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            self.time_elapsed_meter.update(
                time.time() - self.start_time + self.ckpt_time_elapsed
            )
            mem.update(torch.cuda.max_memory_allocated() // 1e9)

            if data_iter % self.logging_conf.log_freq == 0:
                progress.display(data_iter)

        return True

    def _run_steps_on_batch_chunks(
        self,
        chunked_batches: List[Any],
        phase: str,
        loss_meters: Dict[str, AverageMeter],
    ):
        """
        Run the forward / backward as many times as there are chunks in the batch,
        accumulating the gradients on each backward
        """        
        
        for optim in self.optims:   
            optim.zero_grad(set_to_none=True)

        accum_steps = len(chunked_batches)

        amp_type = self.optim_conf.amp.amp_dtype
        assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
        if amp_type == "bfloat16":
            amp_type = torch.bfloat16
        else:
            amp_type = torch.float16
        
        for i, chunked_batch in enumerate(chunked_batches):
            ddp_context = (
                self.model.no_sync()
                if i < accum_steps - 1
                else contextlib.nullcontext()
            )

            with ddp_context:
                with torch.cuda.amp.autocast(
                    enabled=self.optim_conf.amp.enabled,
                    dtype=amp_type,
                ):
                    loss_dict, predictions = self._step(
                        chunked_batch, self.model, phase, loss_meters
                    )


                loss = loss_dict["objective"]
                loss_key = f"Loss/{phase}_loss_objective"
                batch_size = chunked_batch["images"].shape[0]

                if not math.isfinite(loss.item()):
                    print("loss_dict: ", loss_dict)
                    error_msg = f"Loss is {loss.item()}, attempting to stop training"
                    logging.error(error_msg)
                    return

                loss /= accum_steps
                self.scaler.scale(loss).backward()
                loss_meters[loss_key].update(loss.item(), batch_size)
            
            batch = chunked_batch
            y_hat = predictions
            output_dir = self.exp_name
            os.makedirs(f"logs/{output_dir}", exist_ok=True)

            if self.rank == 0 and self.steps[phase] % 10 == 0 and y_hat.get("smplx_params") is not None:
                os.makedirs(f"logs/{output_dir}/smplx_vis", exist_ok=True)
                pred_smplx_params = y_hat["smplx_params"]  # (N, S, D)
                B, S, D = pred_smplx_params.shape
                pred_smplx_params = smplx_params_from145_to184(pred_smplx_params.reshape(-1, D)).reshape(B, S, -1)
                gt_smplx_params = batch["smplx_params_world_list"]
                rbg_images = batch["images"]  # [B, S, 3, H, W]
                intrinsic = batch["intrinsics"]  # [B, S, 3, 3]
                
                sampled_idx_list = y_hat["sampled_idx_list"]
                gt_smplx_params_sampled = []
                for i in range(len(gt_smplx_params)):
                    gt_smplx_params_sampled.append(gt_smplx_params[i][sampled_idx_list[i]])
                gt_smplx_params_sampled = torch.stack(gt_smplx_params_sampled, dim=0)  # (N, S, D)

                B, S, D = gt_smplx_params_sampled.shape # (N, S, 184)
                gt_smplx_params = gt_smplx_params_sampled
                # gt_smplx_params_184 = gt_smplx_params_sampled.reshape(-1, D)
                # gt_smplx_params_145 = smplx_params_from184_to145(gt_smplx_params_184) # (N, S, 145)
                # smplx_vis_dict = {
                #     "gt_smplx_params": gt_smplx_params_sampled,
                #     "pred_smplx_params": y_hat["smplx_params"],
                #     "intrinsic": intrinsic, 
                #     "rgb_images": rbg_images,
                # }
                # torch.save(smplx_vis_dict, f"logs/{output_dir}/smplx_vis/smplx_gt_epoch{self.epoch}_step{self.steps[phase]}.pt")
                os.makedirs(f"logs/{output_dir}/smplx_overlay_gt", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/smplx_overlay_pred", exist_ok=True)
                for i in range(S):
                    rbg_images_each = rbg_images[0, i].permute(1, 2, 0).float().cpu().numpy()

                    verts_gt, faces = get_smplx_mesh(gt_smplx_params[0][i].unsqueeze(0), "neutral", self.smplx_models)
                    verts_gt_np = verts_gt.detach().float().cpu().numpy().astype(np.float64)
                    smplx_overlay_gt = visualize_full(rbg_images_each, verts_gt_np, faces, intrinsic[0, i, 0, 0].item())
                    smplx_overlay_gt = (smplx_overlay_gt * 255).clip(0, 255).astype(np.uint8)
                    cv2.imwrite(f"logs/{output_dir}/smplx_overlay_gt/smplx_overlay_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", smplx_overlay_gt)

                    verts_pred, faces = get_smplx_mesh(pred_smplx_params[0][i].unsqueeze(0), "neutral", self.smplx_models)
                    verts_pred_np = verts_pred.detach().float().cpu().numpy().astype(np.float64)
                    smplx_overlay_pred = visualize_full(rbg_images_each, verts_pred_np, faces, intrinsic[0, i, 0, 0].item())
                    smplx_overlay_pred = (smplx_overlay_pred * 255).clip(0, 255).astype(np.uint8)
                    cv2.imwrite(f"logs/{output_dir}/smplx_overlay_pred/smplx_overlay_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", smplx_overlay_pred)

            #     densepose_maps_list = y_hat['densepose_maps_list']  # List of [B, 3, H, W]
            #     B, S, C, H, W = densepose_maps_list[0].shape
            #     os.makedirs("output4", exist_ok=True)
            #     # os.makedirs("output4/rgb_images", exist_ok=True)
            #     # os.makedirs("output4/full_masks", exist_ok=True)
            #     # os.makedirs("output4/dynamic_mask", exist_ok=True)
            #     os.makedirs("output4/track_p3d", exist_ok=True)
            #     os.makedirs("output4/pred_dynamic", exist_ok=True)
            #     # os.makedirs("output4/world_points", exist_ok=True)

            #     pred_dynamic = y_hat["pointmaps_invariant"]  # (B, S, S, H, W, 3)
            #     pred_dynamic = torch.stack(pred_dynamic, dim=1)

            #     # batch["track_p3d"] torch.Size([12, 3, 3, 518, 518, 3])                          
            #     # batch["images"] torch.Size([12, 3, 3, 518, 518])                                
            #     # world_points torch.Size([12, 3, 518, 518, 3])
            #     frm = 0
            #     for i in range(S):
            #         # cv2.imwrite(f"output4/rgb_images/rgb_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", np.clip(rbg_images[0, i].permute(1, 2, 0).detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8))
            #         # cv2.imwrite(f"output4/full_masks/full_mask_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", (full_masks[0, i].detach().cpu().numpy() * 255.0).astype(np.uint8))
            #         save_pcl(f"output4/track_p3d/track_p3d_epoch{self.epoch}_step{self.steps[phase]}_view{i}.ply", batch["track_p3d"][0, i, frm].detach().cpu().numpy(), batch["images"][0, frm].permute(1, 2, 0).detach().cpu().numpy())
            #         save_pcl(f"output4/pred_dynamic/pred_dynamic_epoch{self.epoch}_step{self.steps[phase]}_view{i}.ply", pred_dynamic[0, i, frm].detach().cpu().numpy(), batch["images"][0, frm].permute(1, 2, 0).detach().cpu().numpy())
            #         # save_pcl(f"output4/world_points/world_point_epoch{self.epoch}_step{self.steps[phase]}_view{i}.ply", batch["world_points"][0, i].detach().cpu().numpy(), batch["images"][0, i].permute(1, 2, 0).detach().cpu().numpy())
            #         # cv2.imwrite(f"output4/dynamic_mask/dynamic_mask_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", (batch["dynamic_mask"][0, i].detach().cpu().numpy() * 255.0).astype(np.uint8))
            if self.rank == 0 and self.steps[phase] % 10 == 0:
                B, S, H, W, _ =  batch["images"].shape
                # torch.Size([1, 3, 518, 518, 3])
                os.makedirs(f"logs/{output_dir}", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/rgb_images", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/densepose", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/densepose_maps_mask", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/densepose_gt", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/human_mask_pred", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/variant_point_map", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/pointmaps_mask", exist_ok=True)
                os.makedirs(f"logs/{output_dir}/depth_mask", exist_ok=True)
                # os.makedirs(f"logs/{output_dir}/dynamic_points", exist_ok=True)
                # os.makedirs(f"logs/{output_dir}/track3d", exist_ok=True)
                if "densepose_maps_variant_list" in y_hat:
                    densepose_maps_list = y_hat['densepose_maps_variant_list']  # List of [B, 3, H, W]
                    # human_mask_list = y_hat["human_mask_maps_list"]
                    densepose = batch['densepose']
                if "densepose_maps_mask" in y_hat:
                    densepose_maps_list = y_hat['densepose_maps_mask']  # List of [B, 3, H, W]
                    densepose = batch['densepose']
                for i in range(min(S, 5)):
                    # frm = 0
                    # dynamic_point_map = pred_dynamic[0, i, frm].detach().cpu().numpy()
                    color = np.clip(batch["images"][0, i].permute(1, 2, 0).detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)
                    intrinsic = batch["intrinsics"][0, i].detach().cpu().numpy()
                    if "pointmaps_variant" in y_hat:
                        pred_variant_point_map = y_hat["pointmaps_variant"][0, i].detach().cpu().numpy()  # (H, W, 3)
                        variant_points_rgb = render_point_map(pred_variant_point_map, color, intrinsic)
                        cv2.imwrite(f"logs/{output_dir}/variant_point_map/variant_points_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", variant_points_rgb)
                    if "pointmaps_mask" in y_hat:
                        pred_mask = y_hat["pointmaps_mask"][0, i].detach().cpu().numpy()  # (H, W, 3)
                        mask_rgb = render_point_map(pred_mask, color, intrinsic)
                        cv2.imwrite(f"logs/{output_dir}/pointmaps_mask/mask_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", mask_rgb)
                    if "depth_mask" in y_hat:
                        depth_mask = y_hat["depth_mask"][0, i].detach().cpu().numpy().squeeze(-1)  # (H, W)
                        # print("depth_mask: ", depth_mask.shape, depth_mask.max(), depth_mask.min())
                        depth_mask = np.clip((depth_mask - depth_mask.min()) / (depth_mask.max() - depth_mask.min() + 1e-8) * 255.0, 0, 255).astype(np.uint8)
                        cv2.imwrite(f"logs/{output_dir}/depth_mask/depth_mask_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", depth_mask)
                    cv2.imwrite(f"logs/{output_dir}/rgb_images/rgb_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", color)
                    if "densepose_maps_variant_list" in y_hat:
                        cv2.imwrite(f"logs/{output_dir}/densepose/densepose_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", np.clip(densepose_maps_list[0][i].detach().cpu().float().numpy() * 255.0, 0, 255).astype(np.uint8))
                        cv2.imwrite(f"logs/{output_dir}/densepose_gt/densepose_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", (np.clip(densepose[0, i].detach().cpu().float().numpy(), 0, 1) * 255.0).astype(np.uint8))
                        # cv2.imwrite(f"logs/{output_dir}/human_mask_pred/human_mask_pred_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", np.clip(human_mask_list[0][i].detach().cpu().float().numpy() * 255.0, 0, 255).astype(np.uint8))
                    if "densepose_maps_mask" in y_hat:
                        cv2.imwrite(f"logs/{output_dir}/densepose_maps_mask/densepose_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", np.clip(densepose_maps_list[0][i].detach().cpu().float().numpy() * 255.0, 0, 255).astype(np.uint8))
                        cv2.imwrite(f"logs/{output_dir}/densepose_gt/densepose_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", (np.clip(densepose[0, i].detach().cpu().float().numpy(), 0, 1) * 255.0).astype(np.uint8))
                    
                    # dynamic_points_rgb = render_point_map(dynamic_point_map, color, intrinsic)
                    # gt_track_rgb = render_point_map(batch["track_p3d"][0, i, frm].detach().cpu().numpy(), color, intrinsic)
                    # cv2.imwrite(f"output4/dynamic_points/dynamic_points_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", dynamic_points_rgb)
                    # cv2.imwrite(f"output4/track3d/track3d_epoch{self.epoch}_step{self.steps[phase]}_view{i}.png", gt_track_rgb)




    def _apply_batch_repetition(self, batch: Mapping) -> Mapping:
        """
        Applies a data augmentation by concatenating the original batch with a
        flipped version of itself.
        """
        tensor_keys = [
            "images", "depths", "extrinsics", "intrinsics", 
            "cam_points", "world_points", "point_masks"
        ]
        string_keys = ["seq_name"]
        
        for key in tensor_keys:
            if key in batch:
                original_tensor = batch[key]
                batch[key] = torch.concatenate([original_tensor, 
                                                torch.flip(original_tensor, dims=[1])], 
                                                dim=0)
        
        for key in string_keys:
            if key in batch:
                batch[key] = batch[key] * 2
        
        return batch

    def _process_batch(self, batch: Mapping):
        if self.data_conf.train.common_config.repeat_batch:
            batch = self._apply_batch_repetition(batch)
        # Normalize camera extrinsics and points. The function returns new tensors.
        normalized_extrinsics, normalized_cam_points, normalized_world_points, normalized_depths, normalized_track_p3d, smplx_params_world_list, scale = \
            normalize_camera_extrinsics_and_points_batch(
                extrinsics=batch["extrinsics"],
                cam_points=batch["cam_points"],
                world_points=batch["world_points"],
                depths=batch["depths"],
                track_p3d=batch["track_p3d"] if "track_p3d" in batch else None, 
                point_masks=batch["point_masks"], 
                smplx_params_world_list=batch["smplx_params_world_list"], 
                smplx_models=self.smplx_models, 
                smplx_device=self.device
            )

        # Replace the original values in the batch with the normalized ones.
        batch["extrinsics"] = normalized_extrinsics
        batch["cam_points"] = normalized_cam_points
        batch["world_points"] = normalized_world_points
        batch["depths"] = normalized_depths
        batch["smplx_params_world_list"] = smplx_params_world_list
        batch["scale"] = scale

        # normalized_track_p3d:     torch.Size([5, 4, 4, 518, 518, 3])                                                                                                            
        # normalized_world_points:  torch.Size([5, 4, 518, 518, 3])                                                                                                            
        # human_mask shape:         torch.Size([5, 4, 518, 518]) 
        # point_masks:              torch.Size([5, 4, 518, 518])
        # ambiguous_mask            torch.Size([5, 4, 518, 518])

        # normalized_world_points_expand = normalized_world_points.unsqueeze(2).expand(-1, -1, normalized_track_p3d.shape[2], -1, -1, -1)
        # static_mask = batch["point_masks"] & (~batch["full_masks"])
        # human_mask_expand = batch["dynamic_mask"].unsqueeze(2).unsqueeze(-1).expand(-1, -1, normalized_track_p3d.shape[2], -1, -1, 3)
        # static_mask_expand = static_mask.unsqueeze(2).unsqueeze(-1).expand(-1, -1, normalized_track_p3d.shape[2], -1, -1, 3)
        # merged_track_p3d = normalized_track_p3d * human_mask_expand + normalized_world_points_expand * static_mask_expand
        # merged_track_p3d = merged_track_p3d.permute(0, 2, 1, 3, 4, 5).contiguous()
        # batch["track_p3d"] = merged_track_p3d
        # batch["static_mask"] = static_mask
        return batch

    def _process_batch_smplx_data(self, batch: Mapping):
        B, S, width, height, C = batch["world_points"].shape
        smplx_params_aa = batch["smplx_params_world_list"] # [[H, S, 184]]
        human_mask_list = batch["human_mask_list"]
        cam_int = batch["intrinsics"] # torch.Size([B, 10, 3, 3])
        cam_ext = batch["extrinsics"] # torch.Size([B, 10, 3, 4])
        
        densepose_per_img, track_p3d_per_img, dynamic_mask_per_img = render_densepose(
            smplx_params_list=smplx_params_aa,
            human_mask_list=human_mask_list, 
            intrinsics=cam_int, 
            extrinsics=cam_ext,
            image_size=(height, width),
            densepose_rgb=self.global_densepose_rgb,
            smplx_models=self.smplx_models,
            device=self.device,
            res=518,
        )
        batch["densepose"] = densepose_per_img / 255.0
        batch["track_p3d"] = track_p3d_per_img
        batch["dynamic_mask"] = dynamic_mask_per_img
        # batch["densepose"] = None
        # batch["track_p3d"] = None
        # batch["dynamic_mask"] = None
        return batch


    def _step(self, batch, model: nn.Module, phase: str, loss_meters: dict):
        """
        Performs a single forward pass, computes loss, and logs results.
        
        Returns:
            A dictionary containing the computed losses.
        """
        # Forward pass
        y_hat = model.forward(batch)
        
        # Loss computation
        loss_dict = self.loss(y_hat, batch, self.smplx_models)
        
        # Combine all data for logging
        log_data = {**y_hat, **loss_dict, **batch}

        self._update_and_log_scalars(log_data, phase, self.steps[phase], loss_meters)
        self._log_tb_visuals(log_data, phase, self.steps[phase])
        if self.mode == "val":
            self._log_visual_smpl(log_data, phase, self.steps[phase])

        self.steps[phase] += 1
        return loss_dict, y_hat
    
    def _log_visual_smpl(self, data: Mapping, phase: str, step: int) -> None:
        # visualize_smpl
        R = torch.eye(3).unsqueeze(0).repeat(data["images"].shape[0],1,1).to(data["images"].device)
        T = torch.zeros(data["images"].shape[0],3).to(data["images"].device)
        visualize_smpl(
                       smpl_param=data["smpl_params_list"][-1], 
                    #    smpl_param=data["smpl_params"], 
                       kpts=data["kp2d"], 
                       bbx_xys=data["bbx_xys"], 
                       image=data["images"], 
                       K_fullimg=data["intrinsics"],
                       R=R,
                       T=T,
                       body_model=self.body_model,
                       )

    def _update_and_log_scalars(self, data: Mapping, phase: str, step: int, loss_meters: dict):
        """Updates average meters and logs scalar values to TensorBoard."""
        keys_to_log = self._get_scalar_log_keys(phase)
        batch_size = data['extrinsics'].shape[0]
        
        for key in keys_to_log:
            if key in data:
                value = data[key].item() if torch.is_tensor(data[key]) else data[key]
                loss_meters[f"Loss/{phase}_{key}"].update(value, batch_size)
                if step % self.logging_conf.log_freq == 0 and self.rank == 0:
                    self.tb_writer.log(f"Values/{phase}/{key}", value, step)
                    wandb.log(
                        {f"Values/{phase}/{key}": value},
                        step=step
                    )

    def _log_tb_visuals(self, batch: Mapping, phase: str, step: int) -> None:
        """Logs image or video visualizations to TensorBoard."""
        if not (
            self.logging_conf.log_visuals
            and (phase in self.logging_conf.log_visual_frequency)
            and self.logging_conf.log_visual_frequency[phase] > 0
            and (step % self.logging_conf.log_visual_frequency[phase] == 0)
            and (self.logging_conf.visuals_keys_to_log is not None)
        ):
            return

        if phase in self.logging_conf.visuals_keys_to_log:
            keys_to_log = self.logging_conf.visuals_keys_to_log[phase][
                "keys_to_log"
            ]
            assert (
                len(keys_to_log) > 0
            ), "Need to include some visual keys to log"
            modality = self.logging_conf.visuals_keys_to_log[phase][
                "modality"
            ]
            assert modality in [
                "image",
                "video",
            ], "Currently only support video or image logging"

            name = f"Visuals/{phase}"

            visuals_to_log = torchvision.utils.make_grid(
                [
                    torchvision.utils.make_grid(
                        batch[key][0],  # Ensure batch[key][0] is tensor and has at least 3 dimensions
                        nrow=self.logging_conf.visuals_per_batch_to_log,
                    )
                    for key in keys_to_log if key in batch and batch[key][0].dim() >= 3
                ],
                nrow=1,
            ).clamp(-1, 1)

            visuals_to_log = visuals_to_log.cpu()
            if visuals_to_log.dtype == torch.bfloat16:
                visuals_to_log = visuals_to_log.to(torch.float16)
            visuals_to_log = visuals_to_log.numpy()

            self.tb_writer.log_visuals(
                name, visuals_to_log, step, self.logging_conf.video_logging_fps
            )




def chunk_batch_for_accum_steps(batch: Mapping, accum_steps: int) -> List[Mapping]:
    """Splits a batch into smaller chunks for gradient accumulation."""
    if accum_steps == 1:
        return [batch]
    return [get_chunk_from_data(batch, i, accum_steps) for i in range(accum_steps)]

def is_sequence_of_primitives(data: Any) -> bool:
    """Checks if data is a sequence of primitive types (str, int, float, bool)."""
    return (
        isinstance(data, Sequence)
        and not isinstance(data, str)
        and len(data) > 0
        and isinstance(data[0], (str, int, float, bool))
    )

def get_chunk_from_data(data: Any, chunk_id: int, num_chunks: int) -> Any:
    """
    Recursively splits tensors and sequences within a data structure into chunks.

    Args:
        data: The data structure to split (e.g., a dictionary of tensors).
        chunk_id: The index of the chunk to retrieve.
        num_chunks: The total number of chunks to split the data into.

    Returns:
        A chunk of the original data structure.
    """
    if isinstance(data, torch.Tensor) or is_sequence_of_primitives(data):
        # either a tensor or a list of primitive objects
        # assert len(data) % num_chunks == 0
        start = (len(data) // num_chunks) * chunk_id
        end = (len(data) // num_chunks) * (chunk_id + 1)
        return data[start:end]
    elif isinstance(data, Mapping):
        return {
            key: get_chunk_from_data(value, chunk_id, num_chunks)
            for key, value in data.items()
        }
    elif isinstance(data, str):
        # NOTE: this is a hack to support string keys in the batch
        return data
    elif isinstance(data, Sequence):
        return [get_chunk_from_data(value, chunk_id, num_chunks) for value in data]
    else:
        return data

def visualize(img, verts, faces, focal_length, rotate_flag=False):

    if rotate_flag:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    h, w, c = img.shape
    renderer = Renderer(focal_length=focal_length, img_w=w, img_h=h, faces=faces)
    front_view = renderer.render_front_view(verts.unsqueeze(0).detach().cpu().numpy(), bg_img_rgb=img[:, :].copy())
    return front_view[:, :, ::-1]
    # cv2.imwrite(os.path.join(output_dir, str(i)+'_'+image_path.split('/')[-4]+image_path.split('/')[-1]), front_view[:, :, ::-1])

import trimesh
def save_mesh(verts, faces, path):
    mesh = trimesh.Trimesh(vertices=verts.cpu().numpy(), faces=faces.cpu().numpy())
    mesh.export(path)

def annotate_image(image, kpts, bbx_xys):
    # kpts: [L, N, 2]
    # bbx: [L, 3]
    kpts = kpts[:, 0]
    # print("kpts: ", kpts.shape)
    for i in range(image.shape[0]):
        for j in range(kpts.shape[1]):
            # check inside images
            if kpts[i,j,0] >=0 and kpts[i,j,0] < image.shape[2] and kpts[i,j,1] >=0 and kpts[i,j,1] < image.shape[1]:
                cv2.circle(image[i], (int(kpts[i,j,0]), int(kpts[i,j,1])), 2, (0,255,0), -1)
            
        x_center, y_center, bbx_s = bbx_xys[i, 0]
        half_size = bbx_s * 200 / 2
        
        x1 = int(x_center - half_size)
        y1 = int(y_center - half_size)
        x2 = int(x_center + half_size)
        y2 = int(y_center + half_size)
        # print(f"Left top: ({x1}, {y1}) Right bottom: ({x2}, {y2})")
        
        # Draw rectangle
        color, thickness = (0, 255, 0), 2
        cv2.rectangle(image[i], (x1, y1), (x2, y2), color, thickness)
        
        # x1, y1, x2, y2 = int(bbx_xys[i,0]), int(bbx_xys[i,1]), int(bbx_xys[i,2]), int(bbx_xys[i,3])
        # cv2.rectangle(image[i], (x1, y1), (x2, y2), (255,0,0), 2)
    return image

def visualize_smpl(smpl_param, image, kpts, bbx_xys, K_fullimg, R, T, body_model, save_dir="./output_vis_smpl"):
    poses, trans, betas = smpl_param[..., :144].squeeze(1), smpl_param[..., 144:144+3].squeeze(1), smpl_param[..., 144+3:144+3+10].squeeze(1)
    body_pose_rot6d, global_orient_rot6d = poses[..., 6:].reshape(poses.shape[0], -1, 6), poses[..., :6].reshape(poses.shape[0], 1, 6)
    body_pose_aa, global_orient_aa = rot6d_to_axis_angle(body_pose_rot6d).reshape(poses.shape[0], -1, 3), rot6d_to_axis_angle(global_orient_rot6d).reshape(poses.shape[0], 3)

    # batch_size = body_pose_aa.shape[0]
    # device = body_pose_aa.device
    smpl_outout = body_model(
        body_pose=body_pose_aa[:, :21], 
        global_orient=global_orient_aa,
        transl=trans, 
        betas=betas)
        # jaw_pose=torch.zeros(batch_size, 1, 3).to(device),
        # leye_pose=torch.zeros(batch_size, 1, 3).to(device),
        # reye_pose=torch.zeros(batch_size, 1, 3).to(device),
        # left_hand_pose=torch.zeros(batch_size, 15, 3).to(device),
        # right_hand_pose=torch.zeros(batch_size, 15, 3).to(device),
        # expression=torch.zeros(batch_size, 10).to(device))
    _, vertices = torch.tensor(smpl_outout.joints), torch.tensor(smpl_outout.vertices).float()
    faces = torch.tensor(body_model.faces)
    # please save as .obj file to local
    os.makedirs(save_dir, exist_ok=True)
    for i in range(vertices.shape[0]):
        save_mesh(vertices[i], faces, os.path.join(save_dir, f"smpl_{i}.obj"))
    
    image = (image.squeeze(1).permute(0,2,3,1).cpu().numpy() * DEFAULT_STD + DEFAULT_MEAN).astype(np.float32)
    image = np.ascontiguousarray(image)
    image = annotate_image(image, kpts.cpu().numpy(), bbx_xys.cpu().numpy())
    focal_length = K_fullimg[:, 0, 0, 0]

    success = True
    for i in range(image.shape[0]):
        vis_img = visualize(image[i], vertices[i], faces, focal_length[i].cpu().numpy())
        success &= cv2.imwrite(os.path.join(save_dir, f"vis_smpl_{i}.png"), vis_img)
    # print("write success:", success, "dtype:", vis_img.dtype, "shape:", vis_img.shape)
    
    # with torch.cuda.amp.autocast(enabled=False):
    #     color = render_color(vertices.float(), faces.int(), R.float(), T.float(), K_fullimg.squeeze(1).float(), image_size=(518, 518))
    # (40,1,3,518,518) (40,256,256,3)
    # RGB -> BGR
    
    # vis_img = 0.5 * image + 0.5 * color
    # vis_img = np.clip(vis_img[..., ::-1], 0, 255).astype(np.uint8)
    # print("vis_img: ", vis_img)

# [[[1.3133e+03, 0.0000e+00, 2.5986e+02],
# [0.0000e+00, 1.3133e+03, 2.5986e+02],
# [0.0000e+00, 0.0000e+00, 1.0000e+00]]],

# self.trans_cams[seq_name][i]:  [     1.4304    -0.70072    -0.22592]                                                                                │·······················
# self.trans_cams[seq_name][i]:  [   0.058656    -0.62515   -0.030675]                                                                                │·······················
# self.trans_cams[seq_name][i]:  [   0.062307    -0.57434    -0.28413]                                                                                │·······················
# self.trans_cams[seq_name][i]:  [  -0.011455    -0.59387   -0.045574]

# export FLASH_ATTENTION_FORCE_DISABLE=0
# export PYTORCH_ENABLE_FLASH_SDP=1
# export PYTORCH_ENABLE_MEM_EFFICIENT_SDP=1
# export PYTORCH_ENABLE_MATH_SDP=0