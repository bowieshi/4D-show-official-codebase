# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import logging
from typing import Optional, Tuple
from vggt.utils.geometry import closed_form_inverse_se3
from train_utils.general import check_and_fix_inf_nan
import sys
sys.path.append('/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR')
from densepose.smplx_utils import transform_smplx_unique_ext

def check_valid_tensor(input_tensor: Optional[torch.Tensor], name: str = "tensor") -> None:
    """
    Check if a tensor contains NaN or Inf values and log a warning if found.
    
    Args:
        input_tensor: The tensor to check
        name: Name of the tensor for logging purposes
    """
    if input_tensor is not None:
        if torch.isnan(input_tensor).any() or torch.isinf(input_tensor).any():
            logging.warning(f"NaN or Inf found in tensor: {name}")


def normalize_camera_extrinsics_and_points_batch(
    extrinsics: torch.Tensor,
    cam_points: Optional[torch.Tensor] = None,
    world_points: Optional[torch.Tensor] = None,
    depths: Optional[torch.Tensor] = None,
    track_p3d: Optional[torch.Tensor] = None,
    scale_by_points: bool = True, 
    point_masks: Optional[torch.Tensor] = None,
    smplx_params_world_list: Optional[list] = None,
    smplx_models: Optional[dict] = None, 
    smplx_device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Normalize camera extrinsics and corresponding 3D points.
    
    This function transforms the coordinate system to be centered at the first camera
    and optionally scales the scene to have unit average distance.
    
    Args:
        extrinsics: Camera extrinsic matrices of shape (B, S, 3, 4)
        cam_points: 3D points in camera coordinates of shape (B, S, H, W, 3) or (*,3)
        world_points: 3D points in world coordinates of shape (B, S, H, W, 3) or (*,3)
        depths: Depth maps of shape (B, S, H, W)
        scale_by_points: Whether to normalize the scale based on point distances
        point_masks: Boolean masks for valid points of shape (B, S, H, W)
    
    Returns:
        Tuple containing:
        - Normalized camera extrinsics of shape (B, S, 3, 4)
        - Normalized camera points (same shape as input cam_points)
        - Normalized world points (same shape as input world_points)
        - Normalized depths (same shape as input depths)
    """
    # Validate inputs
    check_valid_tensor(extrinsics, "extrinsics")
    check_valid_tensor(cam_points, "cam_points")
    check_valid_tensor(world_points, "world_points")
    check_valid_tensor(depths, "depths")
    check_valid_tensor(track_p3d, "track_p3d")

    B, S, _, _ = extrinsics.shape
    device = extrinsics.device
    assert device == torch.device("cpu")


    # Convert extrinsics to homogeneous form: (B, N, 4, 4)
    extrinsics_homog = torch.cat(
        [
            extrinsics,
            torch.zeros((B, S, 1, 4), device=device),
        ],
        dim=-2,
    )
    extrinsics_homog[:, :, -1, -1] = 1.0

    # first_cam_extrinsic_inv, the inverse of the first camera's extrinsic matrix
    # which can be also viewed as the cam_to_world extrinsic matrix
    first_cam_extrinsic_inv = closed_form_inverse_se3(extrinsics_homog[:, 0])
    # new_extrinsics = torch.matmul(extrinsics_homog, first_cam_extrinsic_inv)
    new_extrinsics = torch.matmul(extrinsics_homog, first_cam_extrinsic_inv.unsqueeze(1))  # (B,N,4,4)

    if smplx_params_world_list != None:
        # smplx_params_world_list:  12                                                                                                                                   
        # smplx_params_world_list[0] shape: torch.Size([3, 3, 184])                                                                                                      
        # smplx_params_world_list[1] shape: torch.Size([4, 3, 184])

        smplx_params_world_list_transformed = []
        extrinsics_homog = extrinsics_homog.to(smplx_device)
        for i, smplx_params in enumerate(smplx_params_world_list):
            # smplx_params [N_h, S, 184]
            N_h, S, D = smplx_params.shape
            check_valid_tensor(smplx_params, "smplx_params")
            smplx_params = smplx_params.to(smplx_device)
            extrinsics_S = extrinsics_homog[i].unsqueeze(0).expand(N_h, -1, -1, -1) # (N_h, S, 4, 4)
            smplx_params_transformed = transform_smplx_unique_ext(smplx_params, extrinsics_S, smplx_models)
            smplx_params_transformed = smplx_params_transformed.reshape(N_h, S, D).cpu()
            smplx_params_world_list_transformed.append(smplx_params_transformed)
        extrinsics_homog = extrinsics_homog.cpu()
    else:
        smplx_params_world_list_transformed = None


    if world_points is not None:
        # since we are transforming the world points to the first camera's coordinate system
        # we directly use the cam_from_world extrinsic matrix of the first camera
        # instead of using the inverse of the first camera's extrinsic matrix
        R = extrinsics[:, 0, :3, :3]
        t = extrinsics[:, 0, :3, 3]
        new_world_points = (world_points @ R.transpose(-1, -2).unsqueeze(1).unsqueeze(2)) + t.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    else:
        new_world_points = None


    if scale_by_points:
        new_cam_points = cam_points.clone()
        new_depths = depths.clone()

        dist = new_world_points.norm(dim=-1)
        dist_sum = (dist * point_masks).sum(dim=[1,2,3])
        valid_count = point_masks.sum(dim=[1,2,3])
        avg_scale = (dist_sum / (valid_count + 1e-3)).clamp(min=1e-6, max=1e6)

        # print("dist: ", dist.shape, dist.mean(), dist.min(), dist.max())
        # print("dist_sum: ", dist_sum)
        # print("valid_count: ", valid_count)
        # print("avg_scale: ", avg_scale)


        new_world_points = new_world_points / avg_scale.view(-1, 1, 1, 1, 1)
        new_extrinsics[:, :, :3, 3] = new_extrinsics[:, :, :3, 3] / avg_scale.view(-1, 1, 1)
        if depths is not None:
            new_depths = new_depths / avg_scale.view(-1, 1, 1, 1)
        if cam_points is not None:
            new_cam_points = new_cam_points / avg_scale.view(-1, 1, 1, 1, 1)
        if track_p3d is not None:
            new_track_p3d = track_p3d / avg_scale.view(-1, 1, 1, 1, 1, 1)
        else:
            new_track_p3d = None
    else:
        return new_extrinsics[:, :, :3], cam_points, new_world_points, depths, track_p3d

    new_extrinsics = new_extrinsics[:, :, :3] # 4x4 -> 3x4
    new_extrinsics = check_and_fix_inf_nan(new_extrinsics, "new_extrinsics", hard_max=None)
    new_cam_points = check_and_fix_inf_nan(new_cam_points, "new_cam_points", hard_max=None)
    new_world_points = check_and_fix_inf_nan(new_world_points, "new_world_points", hard_max=None)
    new_depths = check_and_fix_inf_nan(new_depths, "new_depths", hard_max=None)
    new_track_p3d = check_and_fix_inf_nan(new_track_p3d, "new_track_p3d", hard_max=None)


    return new_extrinsics, new_cam_points, new_world_points, new_depths, new_track_p3d, smplx_params_world_list_transformed, avg_scale





