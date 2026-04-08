# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from pytorch3d.ops import sample_farthest_points

import os
import cv2

from dataclasses import dataclass
from vggt.utils.pose_enc import extri_intri_to_pose_encoding, pose_encoding_to_extri_intri
from train_utils.general import check_and_fix_inf_nan
from math import ceil, floor
from densepose.transform_utils import axis_angle_to_rotation_6d_torch, rot6d_to_axis_angle_torch
from densepose.smplx_utils import get_smplx_joints, smplx_params_from184_to145, smplx_params_from145_to184, project_points
import open3d as o3d
def save_pcl(path, pcl):

    gt_pcd = o3d.geometry.PointCloud()
    gt_pcd.points = o3d.utility.Vector3dVector(pcl)
    o3d.io.write_point_cloud(path, gt_pcd)

@dataclass(eq=False)
class MultitaskLoss(torch.nn.Module):
    """
    Multi-task loss module that combines different loss types for VGGT.
    
    Supports:
    - Camera loss
    - Depth loss 
    - Point loss
    - Tracking loss (not cleaned yet, dirty code is at the bottom of this file)
    """
    def __init__(self, camera=None, point=None, depth=None, dynamic=None, densepose=None, smplx=None, track=None, mask_supervision=None, **kwargs):
        super().__init__()
        # Loss configuration dictionaries for each task
        self.camera = camera
        self.point = point
        self.depth = depth
        self.dynamic = dynamic
        self.densepose = densepose
        self.smplx = smplx
        self.track = track
        self.mask_supervision = mask_supervision

    def forward(self, predictions, batch, smplx_models=None) -> torch.Tensor:
        """
        Compute the total multi-task loss.
        
        Args:
            predictions: Dict containing model predictions for different tasks
            batch: Dict containing ground truth data and masks
            
        Returns:
            Dict containing individual losses and total objective
        """
        total_loss = 0
        loss_dict = {}

        # pose_enc_list:  4 torch.Size([B, S, 9])
        # pointmaps_variant:  torch.Size([B, S, 518, 518, 3])
        # pointmaps_variant_conf:  torch.Size([B, S, 518, 518])
        # pointmaps_invariant:  S torch.Size([B, S, 518, 518, 3])
        # pointmaps_invariant_conf:  S torch.Size([B, S, 518, 518])

        # Camera pose loss - if pose encodings are predicted
        camera_loss_dict = compute_camera_loss(predictions, batch, **self.camera)
        camera_loss = camera_loss_dict["loss_camera"] * self.camera["weight"]
        total_loss = total_loss + camera_loss
        loss_dict.update(camera_loss_dict)
        
        if "pointmaps_variant" in predictions:
            # 3D point reconstruction loss - if world points are predicted
            point_loss_dict = compute_point_loss(predictions, batch, **self.point)
            point_loss = point_loss_dict["loss_conf_point_variant"] + point_loss_dict["loss_reg_point_variant"]
            #  + point_loss_dict["loss_grad_point_variant"]
            point_loss = point_loss * self.point["weight"]
            total_loss = total_loss + point_loss
            loss_dict.update(point_loss_dict)

        if "depth" in predictions:
            depth_loss_dict = compute_depth_loss(predictions, batch, **self.depth)
            depth_loss = depth_loss_dict["loss_conf_depth"] + depth_loss_dict["loss_reg_depth"]
            # + depth_loss_dict["loss_grad_depth"]
            depth_loss = depth_loss * self.depth["weight"]
            total_loss = total_loss + depth_loss
            loss_dict.update(depth_loss_dict)

        # if "pointmaps_invariant" in predictions:
        #     # Dynamic 3D point reconstruction loss - if dynamic world points are predicted
        #     dynamic_point_loss_dict = compute_point_dynamic_loss(predictions, batch, **self.dynamic)
        #     dynamic_point_loss = (dynamic_point_loss_dict["loss_conf_point_invariant"] +
        #                             dynamic_point_loss_dict["loss_reg_point_invariant"] +
        #                             dynamic_point_loss_dict["loss_grad_point_invariant"])
        #     dynamic_point_loss = dynamic_point_loss * self.dynamic["weight"]
        #     total_loss = total_loss + dynamic_point_loss
        #     loss_dict.update(dynamic_point_loss_dict)

        # if "densepose_maps_invariant_list" in predictions:
        #     densepose_loss_dict = compute_densepose_loss_invariant(predictions, batch, **self.densepose)
        #     densepose_loss = 0.1 * densepose_loss_dict["loss_conf_densepose"] + densepose_loss_dict["loss_reg_densepose"] + densepose_loss_dict["loss_grad_densepose"]
        #     densepose_loss = densepose_loss * self.densepose["weight"]
        #     total_loss = total_loss + densepose_loss
        #     loss_dict.update(densepose_loss_dict)

        human_mask_list = None
        gt_smplx_params_sampled = None
        
        if "sampled_idx_list" in predictions:
            sampled_idx_list = predictions["sampled_idx_list"]
            human_mask_list = []
            for i in range(len(predictions["sampled_idx_list"])):
                human_mask_list.append(batch["human_mask_list"][i][sampled_idx_list[i]])
            human_mask_list = torch.stack(human_mask_list, dim=0)  # [B, S, H, W]

            if "apply_mask" in predictions:
                apply_mask = predictions["apply_mask"].float()  # (B,)
                # human_mask_list: 1 is human pixel, 0 is non-human pixel
                # if apply_mask is 1, no change to human_mask (only supervise to human region)
                # if apply_mask is 0, set human_mask to 1 (supervise all pixel)
                human_mask_list = human_mask_list * apply_mask[:, None, None, None] + (1 - apply_mask)[:, None, None, None]
            
            gt_smplx_params = batch["smplx_params_camera_list"]
            gt_smplx_params_sampled = []
            for i in range(len(gt_smplx_params)):
                gt_smplx_params_sampled.append(gt_smplx_params[i][sampled_idx_list[i]])
            gt_smplx_params_sampled = torch.stack(gt_smplx_params_sampled, dim=0)  # (N, S, D)

        if "smplx_params" in predictions:
            smplx_loss_dict = compute_smplx_loss(predictions, batch, human_mask_list=human_mask_list, gt_smplx_params_sampled=gt_smplx_params_sampled, smplx_models=smplx_models, **self.smplx)
            smplx_loss = (50 * smplx_loss_dict["loss_joints_2d"] + 
                          5 * smplx_loss_dict["loss_joints_3d"] + 
                          1 * smplx_loss_dict["loss_smplx_param"] + 
                          1 * smplx_loss_dict["loss_vertices_3d"] +
                          10 * smplx_loss_dict["loss_smplx_transl"] + 
                          10 * smplx_loss_dict["loss_scale"] 
                        #   10 * smplx_loss_dict["loss_chamfer"]
                          )
            smplx_loss = smplx_loss * self.smplx["weight"]
            total_loss = total_loss + smplx_loss
            loss_dict.update(smplx_loss_dict)
        
        if "depth_mask" in predictions:
            mask_depth_loss_dict = compute_depth_loss(predictions, batch, human_mask_list=human_mask_list, **self.mask_supervision)
            mask_depth_loss = mask_depth_loss_dict["loss_reg_depth"] + mask_depth_loss_dict["loss_conf_depth"]
            mask_depth_loss = mask_depth_loss * self.mask_supervision["weight"]
            total_loss = total_loss + mask_depth_loss
            loss_dict.update(mask_depth_loss_dict)
        
        # if "depth_mask_crop" in predictions:
        #     mask_depth_crop_loss_dict = compute_depth_mask_crop_loss(predictions, batch, **self.mask_supervision)
        #     mask_depth_crop_loss = mask_depth_crop_loss_dict["loss_reg_depth_mask_crop"] + mask_depth_crop_loss_dict["loss_conf_depth_mask_crop"]
        #     mask_depth_crop_loss = mask_depth_crop_loss * self.mask_supervision["weight"]
        #     total_loss = total_loss + mask_depth_crop_loss
        #     loss_dict.update(mask_depth_crop_loss_dict)

        # if "densepose_mask_crop" in predictions:
        #     densepose_mask_crop_kwargs = self.mask_supervision if self.mask_supervision is not None else {}
        #     mask_densepose_crop_loss_dict = compute_densepose_mask_crop_loss(predictions, batch, **densepose_mask_crop_kwargs)
        #     mask_densepose_crop_loss = (
        #         mask_densepose_crop_loss_dict["loss_reg_densepose_mask_crop"]
        #         + mask_densepose_crop_loss_dict["loss_conf_densepose_mask_crop"]
        #         + mask_densepose_crop_loss_dict["loss_grad_densepose_mask_crop"]
        #     )
        #     if self.mask_supervision is not None and "weight" in self.mask_supervision:
        #         mask_densepose_crop_loss = mask_densepose_crop_loss * self.mask_supervision["weight"]
        #     elif self.densepose is not None and "weight" in self.densepose:
        #         mask_densepose_crop_loss = mask_densepose_crop_loss * self.densepose["weight"]
        #     total_loss = total_loss + mask_densepose_crop_loss
        #     loss_dict.update(mask_densepose_crop_loss_dict)
        
        if "pointmaps_mask" in predictions:
            mask_point_loss_dict = compute_point_loss(predictions, batch, human_mask_list=human_mask_list, **self.mask_supervision)
            mask_point_loss = mask_point_loss_dict["loss_conf_point_variant"] + mask_point_loss_dict["loss_reg_point_variant"]
            mask_point_loss = mask_point_loss * self.mask_supervision["weight"]
            total_loss = total_loss + mask_point_loss
            loss_dict.update(mask_point_loss_dict)

        if "densepose_maps_variant_list" in predictions and self.densepose is not None:
            densepose_loss_dict = compute_densepose_loss_variant(predictions, batch, human_mask_list=human_mask_list, **self.densepose)
            densepose_loss = densepose_loss_dict["loss_conf_densepose"] + densepose_loss_dict["loss_reg_densepose"] + densepose_loss_dict["loss_grad_densepose"]
            densepose_loss = densepose_loss * self.densepose["weight"]
            total_loss = total_loss + densepose_loss
            loss_dict.update(densepose_loss_dict)
        loss_dict["objective"] = total_loss

        # if total_loss > 50:
        #     # save predictions and batch
        #     torch.save(predictions, "predictions.pth")
        #     torch.save(batch, "batch.pth")
            
        #     # import cv2
        #     # import numpy as np
        #     # for b in range(batch["images"].shape[0]):
        #     #     print("images: ", batch["images"].shape)
        #     #     B, S, C, res, _ = batch["images"].shape
        #     #     for i in range(S):
        #     #         cv2.imwrite(f"output/loss_image_b{b:02d}_s{i:02d}.png", batch["images"][b, i].permute(1, 2, 0).detach().cpu().numpy()[..., ::-1] * 255)
        #     #     # exit()
        #     #     print("depths: ", batch["depths"].shape)
        #     #     B, S, res, _ = batch["depths"].shape
        #     #     for i in range(S):
        #     #         depth = batch["depths"][b, i].detach().cpu().numpy()
        #     #         depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        #     #         ok = cv2.imwrite(f"output/loss_depth_b{b:02d}_s{i:02d}.png", depth_normalized)
        #     #         print("Saved depth image:", ok)

            
        #     exit()
        return loss_dict


def compute_smplx_loss(predictions, batch, human_mask_list=None, gt_smplx_params_sampled=None, smplx_models=None, gamma=1.0, alpha=0.2, eps=1e-6, **kwargs):
    # human_mask_list: [B, S, H, W] list of length B
    # valid_smplx_mask: [H, W] have at least 100 human pixels, otherwise we consider the SMPLX parameters in this frame not valid and do not compute loss for it, to avoid noisy supervision from frames where the human is too small or not visible
    valid_smplx_mask = human_mask_list.sum(dim=[2, 3]) > 100 # (B, S)
    
    # scale loss
    pred_scale_all = predictions["scale"]
    pred_scale = pred_scale_all.mean(dim=1)
    gt_scale = batch["scale"].unsqueeze(-1)
    loss_scale_supervised = F.l1_loss(
        torch.log(pred_scale),
        torch.log(gt_scale),
    )
    mean_scale_per_batch = pred_scale_all.mean(dim=1, keepdim=True)  # (B,1,1)
    loss_scale_consistency = F.l1_loss(
        pred_scale_all,
        mean_scale_per_batch.expand_as(pred_scale_all),
    )
    loss_scale = loss_scale_supervised + 0.2 * loss_scale_consistency


    # # predictions["scale"]:  torch.Size([10, 5, 1])
    # # batch['scale']:  torch.Size([10])
    # pred_scale = predictions["scale"].mean(1)  # (B, S, 1)
    # gt_scale = batch["scale"]
    # # plus a regularization term to make scale the same among sequences in the same batch, to avoid scale drifting issue where the scale can be very different among sequences in the same batch, which can cause instability in training. This is because the scale is only weakly supervised by the camera loss, and without regularization, it can drift to very large or small values for some sequences, which can cause the camera loss to explode and make training unstable. By adding a regularization term that encourages the predicted scales to be similar among sequences in the same batch, we can mitigate this issue and stabilize training.
    # loss_scale = F.l1_loss(torch.log(pred_scale), torch.log(gt_scale), reduction="none") + F.l1_loss(predictions["scale"], predictions["scale"].mean(dim=1, keepdim=True), reduction="none")

    pred_smplx_params_145 = predictions["smplx_params"]  # (N, S, 145)
    
    B, S, D = gt_smplx_params_sampled.shape # (N, S, 184)
    gt_smplx_params_184 = gt_smplx_params_sampled.reshape(-1, D)
    gt_smplx_params_145 = smplx_params_from184_to145(gt_smplx_params_184).reshape(B, S, -1) # (N, S, 145)
    
    # 1. Simple loss: MSE
    loss_smplx_param = F.l1_loss(pred_smplx_params_145, gt_smplx_params_145, reduction="none")
    loss_smplx_transl = F.l1_loss(pred_smplx_params_145[..., 132:135], gt_smplx_params_145[..., 132:135], reduction="none")

    # 2. 3D global joints loss, vertices loss
    pred_smplx_params_184 = smplx_params_from145_to184(pred_smplx_params_145.reshape(-1, 145)) # (N*S, 184)
    pred_vertices_3d, pred_joints_3d = get_smplx_joints(pred_smplx_params_184, "neutral", smplx_models)
    gt_vertices_3d, gt_joints_3d = get_smplx_joints(gt_smplx_params_184, "neutral", smplx_models)

    pred_joints_3d = pred_joints_3d.reshape(B, S, -1, 3)
    gt_joints_3d = gt_joints_3d.reshape(B, S, -1, 3)
    pred_vertices_3d = pred_vertices_3d.reshape(B, S, -1, 3)
    gt_vertices_3d = gt_vertices_3d.reshape(B, S, -1, 3)

    loss_joints_3d = F.l1_loss(pred_joints_3d, gt_joints_3d, reduction="none")
    loss_vertices_3d = F.l1_loss(pred_vertices_3d, gt_vertices_3d, reduction="none")

    # 3. 2D joints loss (not implemented yet, need to project 3D joints to 2D using camera parameters)
    pred_pose_encodings = predictions["pose_enc_list"]
    n_stages = len(pred_pose_encodings)
    gt_extrinsics, gt_intrinsics = batch['extrinsics'], batch['intrinsics']
    image_hw = batch['images'].shape[-2:]

    pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pred_pose_encodings[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)
    # pred_extrinsics:  torch.Size([10, 5, 3, 4])                                                                                                                     
    # pred_scale:  torch.Size([10, 1])
    pred_extrinsics = pred_extrinsics.detach().clone() # avoid gradient flowing into camera loss when computing joints 2D loss
    pred_extrinsics[:, :, :3, 3] *= pred_scale.unsqueeze(-1)  # Apply scale to translation component
    
    # pred_joints_2d = project_points(pred_joints_3d, pred_extrinsics, pred_intrinsics)
    pred_joints_2d = project_points(pred_joints_3d, gt_extrinsics, gt_intrinsics)
    pred_joints_2d_normalized = 2.0 * pred_joints_2d / torch.tensor(image_hw, device=pred_joints_2d.device) - 1.0
    gt_joints_2d = project_points(gt_joints_3d, gt_extrinsics, gt_intrinsics)
    gt_joints_2d_normalized = 2.0 * gt_joints_2d / torch.tensor(image_hw, device=pred_joints_2d.device) - 1.0

    loss_joints_2d = F.l1_loss(pred_joints_2d_normalized, gt_joints_2d_normalized, reduction="none")
    loss_joints_2d = check_and_fix_inf_nan(loss_joints_2d, "loss_joints_2d")

    # chamfer distance between predicted human vertices and human depth map multiply scale, to supervise the predicted scale, no gradient for smplx branch
    # loss_chamfer = compute_chamfer_distance(pred_vertices_3d.detach(), predictions["depth"].detach(), human_mask_list, pred_intrinsics.detach(), predictions["scale"])
    # print("loss_smplx_param: ", loss_smplx_param.shape)
    # print("loss_scale: ", loss_scale.shape)
    # print("loss_joints_3d: ", loss_joints_3d.shape)
    # print("loss_vertices_3d: ", loss_vertices_3d.shape)
    # print("loss_joints_2d: ", loss_joints_2d.shape)
    # print("loss_smplx_transl: ", loss_smplx_transl.shape)
    # print("loss_chamfer: ", loss_chamfer.shape)
    # loss_smplx_param:  torch.Size([8, 5, 145])                                                                                                                        
    # loss_scale:  torch.Size([])                                                                                                                                       
    # loss_joints_3d:  torch.Size([40, 10475, 3])                                                                                                                       
    # loss_vertices_3d:  torch.Size([40, 171, 3])                                                                                                                       
    # loss_joints_2d:  torch.Size([8, 5, 10475, 2])                                                                                                                     
    # loss_smplx_transl:  torch.Size([8, 5, 3])                                                                                                                         
    # loss_chamfer:  torch.Size([8, 5])
    loss_dict = {
        f"loss_smplx_param": (loss_smplx_param * valid_smplx_mask.unsqueeze(-1)).mean(),
        f"loss_scale": loss_scale.mean(),
        f"loss_joints_3d": (loss_joints_3d * valid_smplx_mask.unsqueeze(-1).unsqueeze(-1)).mean(),
        f"loss_vertices_3d": (loss_vertices_3d * valid_smplx_mask.unsqueeze(-1).unsqueeze(-1)).mean(),
        f"loss_joints_2d": (loss_joints_2d * valid_smplx_mask.unsqueeze(-1).unsqueeze(-1)).mean(),
        f"loss_smplx_transl": (loss_smplx_transl * valid_smplx_mask.unsqueeze(-1)).mean(),
        # f"loss_chamfer": (loss_chamfer * valid_smplx_mask).mean(),
    }

    return loss_dict

def depth_to_pointcloud(depth, mask, K):
    """
    depth: (H, W)
    mask: (H, W) bool
    K: (3, 3)
    return: (N, 3)
    """
    device = depth.device
    H, W = depth.shape

    y, x = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing='ij'
    )

    z = depth
    x = x.float()
    y = y.float()

    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]

    X = (x - cx) * z / fx
    Y = (y - cy) * z / fy

    points = torch.stack([X, Y, z], dim=-1)  # (H, W, 3)
    points = points[mask > 0]

    return points


def chamfer_distance(p1, p2):
    """
    p1: (N, 3)
    p2: (M, 3)
    """
    if p1.shape[0] == 0 or p2.shape[0] == 0:
        return torch.tensor(0.0, device=p1.device)
    dist = torch.cdist(p1, p2)  # (N, M)
    cd = dist.min(dim=1)[0].mean() + dist.min(dim=0)[0].mean()
    return cd

def compute_chamfer_distance(pred_vertices, depth_maps, human_mask_list, K, pred_scale):
    """
    pred_vertices: (B, S, V, 3)
    depth_maps: (B, S, H, W)
    human_mask_list: (B, S, H, W)
    K: (B, S, 3, 3)
    """
    B, S = depth_maps.shape[:2]
    pred_vertices = pred_vertices.reshape(-1, *pred_vertices.shape[2:])  # (B*S, V, 3)
    depth_maps = depth_maps.reshape(-1, *depth_maps.shape[2:-1])
    human_mask_list = human_mask_list.reshape(-1, *human_mask_list.shape[2:])
    K = K.reshape(-1, *K.shape[2:])
    pred_scale = pred_scale.reshape(-1, *pred_scale.shape[2:])

    chamfer_distances = []
    pred_vertices, _  = sample_farthest_points(pred_vertices, K=1024)
    # os.makedirs("output", exist_ok=True)
    for i in range(pred_vertices.shape[0]):
        verts = pred_vertices[i]  # (V,3)
        depth = depth_maps[i]
        mask = human_mask_list[i]
        
        # remove 95% percentile of depth values to avoid noisy supervision from far away background points, which can cause the chamfer distance to be very large and make training unstable. This is because the depth maps can be noisy and have outliers, especially in the background regions where there is no human, and these outliers can have very large depth values that can dominate the chamfer distance and cause it to explode. By removing the 95% percentile of depth values, we can mitigate this issue and stabilize training.
        gt_points = depth_to_pointcloud(depth, mask, K[i])
        
        if gt_points.shape[0] == 0:
            chamfer_distances.append(torch.tensor(0.0, device=pred_vertices.device))
            continue
        
        gt_points = gt_points[gt_points[:, 2] < torch.quantile(gt_points[:, 2], 0.8)]  # remove 95% percentile of depth values
        cd = chamfer_distance(verts, gt_points * pred_scale[i].unsqueeze(-1))
        # save verts, gt_points as ply file
        # save_pcl(f"output/verts_{i}.ply", verts.detach().cpu().numpy())
        # save_pcl(f"output/gt_points_{i}.ply", gt_points.detach().cpu().numpy())
        chamfer_distances.append(cd)
        print("cd: ", cd.item())

    return torch.stack(chamfer_distances, dim=0).reshape(B, S)  # (B*S,)

def compute_densepose_loss_variant(
    predictions, batch, human_mask_list=None, gamma=1, alpha=0.05, gradient_loss_fn=None, min_human_pixels=100, eps=1e-6, **kwargs
):
    """
    DensePose loss with:
    - RGB regression on human region
    - Zero-enforcement on non-human region
    - Confidence supervision (human=1, bg=0)
    - Adaptive human-region reweighting
    """

    pred_dp = predictions["densepose_maps_variant_list"]
    pred_conf = predictions["densepose_maps_conf_variant_list"]
    # pred_mask = predictions["human_mask_maps_list"]
    # pred_mask_conf = predictions["human_mask_maps_conf_list"]
    gt_dp = batch["densepose"]                                 # [..., 3]
    gt_dp = check_and_fix_inf_nan(gt_dp, "gt_densepose")  # (B, S, H, W, 3)

    human_mask = batch["full_masks"].float() if human_mask_list is None else human_mask_list.float()
    gt_dp = gt_dp * human_mask.unsqueeze(-1)

    # os.makedirs("output/debug_densepose", exist_ok=True)
    # gt_dp_vis = (gt_dp[0].detach().float().clamp(0, 1) * 255.0).to(torch.uint8).cpu()
    # for s in range(gt_dp_vis.shape[0]):
    #     img = gt_dp_vis[s].numpy()
    #     cv2.imwrite(f"output/debug_densepose/gt_dp_b0_s{s:02d}.png", img[..., ::-1].copy())

    loss_reg_list = []
    loss_conf_list = []
    loss_grad_list = []
    B, S, H, W, C = gt_dp.shape
    for b in range(B):
        mask = human_mask[b]
        num_human = mask.sum()

        if num_human < min_human_pixels:
            dummy = (0.0 * pred_dp[b]).mean()
            loss_reg_list.append(dummy)
            loss_conf_list.append(dummy)
            loss_grad_list.append(dummy)
            continue
            
        total_pixels = mask.numel()
        human_weight = (total_pixels / (num_human + eps)).clamp(min=0.5, max=10).detach()

        # gt_dp[b]:  torch.Size([3, 518, 518, 3])
        # mask:  torch.Size([3, 518, 518])
        # pred_dp[b]:  torch.Size([3, 518, 518, 3])
        # pred_conf[b]:  torch.Size([3, 518, 518])
        # pred_conf:  torch.Size([1, 3, 518, 518])
        # target_conf:  torch.Size([3, 518, 518]) 
        # 1. DensePose RGB regression (human)

    
        mask_rgb = mask.unsqueeze(-1)
        weight_map = torch.ones_like(pred_conf[b]).unsqueeze(-1)
        weight_map[mask_rgb.bool()] = human_weight.to(weight_map.dtype)
        weight_map[~mask_rgb.bool()] = 1.0

        loss_reg = (weight_map * (pred_dp[b] - gt_dp[b]) ** 2).mean()

        pred_conf_safe = pred_conf[b].clamp(min=1e-6, max=1.0)
        loss_conf = (pred_dp[b] - gt_dp[b]) ** 2 * pred_conf_safe.unsqueeze(-1) - alpha * torch.log(pred_conf_safe).unsqueeze(-1)
        loss_conf = (weight_map * loss_conf).mean()


        # # 3. Confidence loss
        # loss_type = "bce"
        # if loss_type == "bce":
        #     target_conf = mask.float().unsqueeze(-1)
        #     loss_map = F.binary_cross_entropy_with_logits(pred_mask[b], target_conf, reduction='none') * pred_mask_conf[b].unsqueeze(-1) - alpha * torch.log(pred_mask_conf[b]).unsqueeze(-1)
        #     # Final weighted loss
        #     loss_conf = (loss_map * weight_map).mean()

        # 4. Optional gradient loss (human only)
        if isinstance(gradient_loss_fn, str) and "gradient" in gradient_loss_fn:
            # Surface normal-based gradient loss
            loss_grad = gradient_loss_multi_scale_wrapper(
                pred_dp[b].reshape(S, H, W, C),
                gt_dp[b].reshape(S, H, W, C),
                mask.reshape(S, H, W),
                gradient_loss_fn=gradient_loss,
                scales=3,
                conf=pred_conf[b].reshape(S, H, W),
            )
        else:
            loss_grad = pred_dp[b].new_tensor(0.0)
        
        loss_reg_list.append(loss_reg)
        loss_conf_list.append(loss_conf)
        loss_grad_list.append(human_weight * loss_grad)
        

    return {
        "loss_reg_densepose": 5 * torch.stack(loss_reg_list).mean(),
        "loss_conf_densepose": 5 * torch.stack(loss_conf_list).mean(),
        "loss_grad_densepose": torch.stack(loss_grad_list).mean(),
    }

# def compute_densepose_loss_invariant(
#     predictions, batch, gamma=0.1, alpha=2, gradient_loss_fn = None, min_human_pixels=100, eps=1e-6, **kwargs
# ):
#     """
#     DensePose loss with:
#     - RGB regression on human region
#     - Zero-enforcement on non-human region
#     - Confidence supervision (human=1, bg=0)
#     - Adaptive human-region reweighting
#     """

#     pred_dp_list = predictions["densepose_maps_list"]          # [..., 3]
#     pred_conf_list = predictions["densepose_maps_conf_list"]   # [..., 1] or [...]

#     gt_dp = batch["densepose"]                                 # [..., 3]
#     gt_dp = check_and_fix_inf_nan(gt_dp, "gt_densepose")  # (B, S, H, W, 3)

#     human_mask = batch["full_masks"] # (B, S, H, W)

#     loss_reg_list = []
#     loss_conf_list = []
#     loss_grad_list = []

#     B, S, H, W, C = gt_dp.shape
#     for b in range(B):
#         mask = human_mask[b]
#         num_human = mask.sum()

#         if num_human < min_human_pixels:
#             dummy = (0.0 * pred_dp_list[0][b]).mean()
#             loss_reg_list.append(dummy)
#             loss_conf_list.append(dummy)
#             loss_grad_list.append(dummy)
#             continue
            
#         total_pixels = mask.numel()
#         human_weight = (total_pixels / (num_human + eps)).clamp(min=0.5, max=10).detach()

#         loss_reg_each_batch = []
#         loss_conf_each_batch = []
#         loss_grad_each_batch = []
#         for pred_dp, pred_conf in zip(pred_dp_list, pred_conf_list):
#             # gt_dp[b]:  torch.Size([3, 518, 518, 3])                                                                                                
#             # mask:  torch.Size([3, 518, 518])                                                                                                       
#             # pred_dp[b]:  torch.Size([3, 518, 518, 3])                                                                                              
#             # pred_conf[b]:  torch.Size([3, 518, 518])                                                                                               
#             # pred_conf:  torch.Size([1, 3, 518, 518])                                                                                               
#             # target_conf:  torch.Size([3, 518, 518]) 
#             # 1. DensePose RGB regression (human)
#             mask_rgb = mask.unsqueeze(-1)
#             loss_reg_human = ((pred_dp[b] - gt_dp[b]) ** 2 * mask_rgb).sum() / (mask_rgb.sum() + eps)
#             # 2. Background DensePose regularization → zero
#             loss_reg_bg = ((pred_dp[b] - gt_dp[b]) ** 2 * (~mask_rgb)).sum() / ((~mask_rgb).sum() + eps)

#             loss_reg = human_weight * loss_reg_human + alpha * loss_reg_bg
#             loss_reg_each_batch.append(loss_reg)
#             # 3. Confidence loss
#             target_conf = mask.int()
#             loss_conf_human = ((pred_conf - target_conf) ** 2 * mask).sum() / (mask.sum() + eps)
#             loss_conf_bg = ((pred_conf - target_conf) ** 2 * (~mask)).sum() / ((~mask).sum() + eps)
#             loss_conf = human_weight * loss_conf_human + alpha * loss_conf_bg
#             loss_conf_each_batch.append(loss_conf)
#             # 4. Optional gradient loss (human only)
#             if "gradient" in gradient_loss_fn:
#                 # Surface normal-based gradient loss
#                 loss_grad = gradient_loss_multi_scale_wrapper(
#                     pred_dp[b].reshape(S, H, W, C),
#                     gt_dp[b].reshape(S, H, W, C),
#                     mask.reshape(S, H, W),
#                     gradient_loss_fn=gradient_loss,
#                     scales=3,
#                     conf=pred_conf[b].reshape(S, H, W),
#                 )
#             else:
#                 loss_grad = pred_dp[b].new_tensor(0.0)
#             loss_grad_each_batch.append(human_weight * loss_grad)
        
#         loss_reg_list.append(torch.stack(loss_reg_each_batch).mean())
#         loss_conf_list.append(torch.stack(loss_conf_each_batch).mean())
#         loss_grad_list.append(torch.stack(loss_grad_each_batch).mean())

#     return {
#         "loss_reg_densepose": torch.stack(loss_reg_list).mean(),
#         "loss_conf_densepose": gamma * torch.stack(loss_conf_list).mean(),
#         "loss_grad_densepose": torch.stack(loss_grad_list).mean(),
#     }

def compute_depth_loss(predictions, batch, human_mask_list=None, gamma=1.0, alpha=0.2, gradient_loss_fn=None, valid_range=-1, **kwargs):
    """
    Compute depth loss.
    
    Args:
        predictions: Dict containing 'depth' and 'depth_conf'
        batch: Dict containing ground truth 'depths' and 'point_masks'
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        gradient_loss_fn: Type of gradient loss to apply
        valid_range: Quantile range for outlier filtering
    """
    pred_depth = predictions['depth'] if human_mask_list is None else predictions['depth_mask']
    pred_depth_conf = predictions['depth_conf'] if human_mask_list is None else predictions['depth_conf_mask']

    gt_depth = batch['depths']  # (B, S, H, W)
    gt_depth = check_and_fix_inf_nan(gt_depth, "gt_depth")
    gt_depth = gt_depth[..., None]              # (B, H, W, 1)
    gt_depth_mask = batch['point_masks'].clone()   # 3D points derived from depth map, so we use the same mask
    if human_mask_list is not None:
        gt_depth = gt_depth * human_mask_list.unsqueeze(-1)  # only supervise depth where human exists
    # save gt_depth to debug
    # gt_depth_debug = gt_depth.detach().cpu().numpy()
    # import numpy as np
    # import cv2
    # os.makedirs("output", exist_ok=True)
    # for b in range(gt_depth_debug.shape[0]):
    #     for s in range(gt_depth_debug.shape[1]):
    #         depth = gt_depth_debug[b, s, ..., 0]
    #         depth_normalized = (depth - np.min(depth)) / (np.max(depth) - np.min(depth) + 1e-8)
    #         depth_normalized = (depth_normalized * 255).astype(np.uint8)
    #         cv2.imwrite(f"output/gt_depth_b{b:02d}_s{s:02d}.png", depth_normalized)

    if gt_depth_mask.sum() < 100:
        # If there are less than 100 valid points, skip this batch
        dummy_loss = (0.0 * pred_depth).mean()
        loss_dict = {f"loss_conf_depth": dummy_loss,
                    f"loss_reg_depth": dummy_loss,
                    f"loss_grad_depth": dummy_loss,}
        return loss_dict

    # NOTE: we put conf inside regression_loss so that we can also apply conf loss to the gradient loss in a multi-scale manner
    # this is hacky, but very easier to implement
    loss_conf, loss_grad, loss_reg = regression_loss(pred_depth, gt_depth, gt_depth_mask, conf=pred_depth_conf,
                                             gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha, valid_range=valid_range)
    loss_grad = loss_grad * 0.0
    loss_dict = {
        f"loss_conf_depth": loss_conf,
        f"loss_reg_depth": loss_reg,    
        f"loss_grad_depth": loss_grad,
    }

    return loss_dict

def compute_depth_mask_crop_loss(predictions, batch, gamma=1.0, alpha=0.2, gradient_loss_fn=None, valid_range=-1, **kwargs):
    """
    Compute depth loss for cropped mask regions (56x56).
    
    Args:
        predictions: Dict containing 'depth_mask_crop', 'depth_conf_mask_crop', 'depth_mask_bbox', 'depth_mask_valid', 'human_masks'
        batch: Dict containing ground truth 'depths' and 'point_masks'
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        gradient_loss_fn: Type of gradient loss to apply
        valid_range: Quantile range for outlier filtering
    """
    pred_depth_crop = predictions['depth_mask_crop']  # (B, S, 56, 56, 1)
    pred_conf_crop = predictions['depth_conf_mask_crop']  # (B, S, 56, 56)
    bboxes = predictions['depth_mask_bbox']  # (B, S, 4)
    valid = predictions['depth_mask_valid']  # (B, S)
    human_masks = predictions['human_masks']  # (B, S, H, W) - sampled masks from forward pass
    
    # print('predictions["depth"]: ', predictions["depth"].shape)
    # print("gt_depth: ", batch["depths"].shape)
    gt_depth = predictions["depth"].squeeze(-1).detach() # (B, S, H, W)
    gt_depth = check_and_fix_inf_nan(gt_depth, "gt_depth")
    gt_depth = gt_depth[..., None]  # (B, S, H, W, 1)
    
    B, S, crop_size, _, _ = pred_depth_crop.shape
    H, W = gt_depth.shape[2:4]
    
    # Create cropped GT depth tensors
    gt_depth_crop_list = []
    mask_crop_list = []
    
    for b in range(B):
        for s in range(S):
            if not valid[b, s]:
                # Invalid bbox, use zeros
                gt_depth_crop_list.append(torch.zeros(crop_size, crop_size, 1, device=gt_depth.device))
                mask_crop_list.append(torch.zeros(crop_size, crop_size, device=gt_depth.device))
                continue
            
            x0, y0, x1, y1 = bboxes[b, s].tolist()
            side = x1 - x0
            
            if side <= 0:
                # Invalid bbox
                gt_depth_crop_list.append(torch.zeros(crop_size, crop_size, 1, device=gt_depth.device))
                mask_crop_list.append(torch.zeros(crop_size, crop_size, device=gt_depth.device))
                continue
            
            # Crop GT depth: [H, W, 1] -> [side, side, 1]
            gt_depth_crop = gt_depth[b, s, y0:y1, x0:x1, :]  # (side, side, 1)
            human_mask_crop = human_masks[b, s, y0:y1, x0:x1]  # (side, side)
            
            # Apply human mask (set outside mask to 0)
            gt_depth_crop = gt_depth_crop * human_mask_crop.unsqueeze(-1)
            
            # Resize to 56x56
            gt_depth_crop = gt_depth_crop.permute(2, 0, 1).unsqueeze(0)  # (1, 1, side, side)
            gt_depth_crop = F.interpolate(gt_depth_crop, size=(crop_size, crop_size), mode='bilinear', align_corners=True)
            gt_depth_crop = gt_depth_crop.squeeze(0).permute(1, 2, 0)  # (56, 56, 1)
            
            # Resize mask to 56x56
            mask_crop = human_mask_crop.unsqueeze(0).unsqueeze(0).float()  # (1, 1, side, side)
            mask_crop = F.interpolate(mask_crop, size=(crop_size, crop_size), mode='nearest')  # (1, 1, 56, 56)
            mask_crop = mask_crop.squeeze(0).squeeze(0)  # (56, 56)
            
            gt_depth_crop_list.append(gt_depth_crop)
            mask_crop_list.append(mask_crop)
            # visualize gt_depth_crop and mask_crop for debugging
            # gt_depth_crop_vis = (gt_depth_crop.detach().float().clamp(0, 1) * 255.0).to(torch.uint8).cpu()
            # mask_crop_vis = (mask_crop.detach().float() * 255.0).to(torch.uint8).cpu()
            # os.makedirs("output/debug_depth_crop", exist_ok=True)
            # cv2.imwrite(f"output/debug_depth_crop/gt_depth_crop_b{b}_s{s}.png", gt_depth_crop_vis.numpy())
            # cv2.imwrite(f"output/debug_depth_crop/mask_crop_b{b}_s{s}.png", mask_crop_vis.numpy())
    
    # Stack into tensors
    gt_depth_crop = torch.stack([d for d in gt_depth_crop_list]).reshape(B, S, crop_size, crop_size, 1)
    mask_crop = torch.stack([m for m in mask_crop_list]).reshape(B, S, crop_size, crop_size)
    
    predictions["gt_depth_crop"] = gt_depth_crop

    # Convert mask to boolean for indexing
    mask_crop = mask_crop > 0.5
    
    # Check if there are valid pixels
    if mask_crop.sum() < 10:
        # If there are less than 100 valid pixels, skip this batch
        dummy_loss = (0.0 * pred_depth_crop).mean()
        loss_dict = {
            f"loss_conf_depth_mask_crop": dummy_loss,
            f"loss_reg_depth_mask_crop": dummy_loss,
            f"loss_grad_depth_mask_crop": dummy_loss,
        }
        return loss_dict
    
    # Compute loss using regression_loss
    loss_conf, loss_grad, loss_reg = regression_loss(
        pred_depth_crop, gt_depth_crop, mask_crop, conf=pred_conf_crop,
        gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha, valid_range=valid_range
    )
    loss_grad = loss_grad * 0.0
    
    loss_dict = {
        f"loss_conf_depth_mask_crop": loss_conf,
        f"loss_reg_depth_mask_crop": loss_reg,
        f"loss_grad_depth_mask_crop": loss_grad,
    }
    
    return loss_dict


def compute_densepose_mask_crop_loss(predictions, batch, gamma=1.0, alpha=0.05, gradient_loss_fn=None, valid_range=-1, **kwargs):
    """
    Compute densepose loss for cropped mask regions (56x56), using same crop format as depth branch.

    Args:
        predictions: Dict containing 'densepose_mask_crop', 'densepose_conf_mask_crop',
                     'depth_mask_bbox', 'depth_mask_valid', 'human_masks'
        batch: Dict containing ground truth 'densepose'
    """
    pred_densepose_crop = predictions['densepose_mask_crop']  # (B, S, 56, 56, 3)
    pred_conf_crop = predictions['densepose_conf_mask_crop']  # (B, S, 56, 56)
    bboxes = predictions['depth_mask_bbox']  # (B, S, 4)
    valid = predictions['depth_mask_valid']  # (B, S)
    human_masks = predictions['human_masks']  # (B, S, H, W)

    gt_densepose = batch['densepose']  # (B, S, H, W, 3)
    gt_densepose = check_and_fix_inf_nan(gt_densepose, "gt_densepose")

    B, S, crop_size, _, _ = pred_densepose_crop.shape

    gt_densepose_crop_list = []
    mask_crop_list = []

    for b in range(B):
        for s in range(S):
            if not valid[b, s]:
                gt_densepose_crop_list.append(torch.zeros(crop_size, crop_size, 3, device=gt_densepose.device))
                mask_crop_list.append(torch.zeros(crop_size, crop_size, device=gt_densepose.device))
                continue

            x0, y0, x1, y1 = bboxes[b, s].tolist()
            side = x1 - x0

            if side <= 0:
                gt_densepose_crop_list.append(torch.zeros(crop_size, crop_size, 3, device=gt_densepose.device))
                mask_crop_list.append(torch.zeros(crop_size, crop_size, device=gt_densepose.device))
                continue

            gt_densepose_crop = gt_densepose[b, s, y0:y1, x0:x1, :]  # (side, side, 3)
            human_mask_crop = human_masks[b, s, y0:y1, x0:x1]  # (side, side)

            gt_densepose_crop = gt_densepose_crop * human_mask_crop.unsqueeze(-1)

            gt_densepose_crop = gt_densepose_crop.permute(2, 0, 1).unsqueeze(0)  # (1, 3, side, side)
            gt_densepose_crop = F.interpolate(gt_densepose_crop, size=(crop_size, crop_size), mode='bilinear', align_corners=True)
            gt_densepose_crop = gt_densepose_crop.squeeze(0).permute(1, 2, 0)  # (56, 56, 3)

            mask_crop = human_mask_crop.unsqueeze(0).unsqueeze(0).float()  # (1, 1, side, side)
            mask_crop = F.interpolate(mask_crop, size=(crop_size, crop_size), mode='nearest')
            mask_crop = mask_crop.squeeze(0).squeeze(0)  # (56, 56)

            gt_densepose_crop_list.append(gt_densepose_crop)
            mask_crop_list.append(mask_crop)

    gt_densepose_crop = torch.stack([d for d in gt_densepose_crop_list]).reshape(B, S, crop_size, crop_size, 3)
    mask_crop = torch.stack([m for m in mask_crop_list]).reshape(B, S, crop_size, crop_size)
    mask_crop = mask_crop > 0.5

    if mask_crop.sum() < 100:
        dummy_loss = (0.0 * pred_densepose_crop).mean()
        loss_dict = {
            f"loss_conf_densepose_mask_crop": dummy_loss,
            f"loss_reg_densepose_mask_crop": dummy_loss,
            f"loss_grad_densepose_mask_crop": dummy_loss,
        }
        return loss_dict

    loss_conf, loss_grad, loss_reg = regression_loss(
        pred_densepose_crop, gt_densepose_crop, mask_crop, conf=pred_conf_crop,
        gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha, valid_range=valid_range
    )

    if isinstance(gradient_loss_fn, str) and "gradient" in gradient_loss_fn:
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred_densepose_crop.reshape(B * S, crop_size, crop_size, 3),
            gt_densepose_crop.reshape(B * S, crop_size, crop_size, 3),
            mask_crop.reshape(B * S, crop_size, crop_size),
            gradient_loss_fn=gradient_loss,
            scales=3,
            conf=pred_conf_crop.reshape(B * S, crop_size, crop_size),
        )
    else:
        loss_grad = (0.0 * pred_densepose_crop).mean()

    loss_dict = {
        f"loss_conf_densepose_mask_crop": 5 * loss_conf,
        f"loss_reg_densepose_mask_crop": 5 * loss_reg,
        f"loss_grad_densepose_mask_crop": loss_grad,
    }

    return loss_dict

def compute_camera_loss(
    predictions,              # predictions dict, contains pose encodings
    batch_data,             # ground truth and mask batch dict
    loss_type="l1",         # "l1" or "l2" loss
    gamma=0.6,              # temporal decay weight for multi-stage training
    pose_encoding_type="absT_quaR_FoV",
    weight_trans=1.0,       # weight for translation loss
    weight_rot=1.0,         # weight for rotation loss
    weight_focal=0.5,       # weight for focal length loss
    **kwargs
):
    # List of predicted pose encodings per stage
    pred_pose_encodings = predictions["pose_enc_list"]
    # Binary mask for valid points per frame (B, N, H, W)
    point_masks = batch_data['point_masks']
    # Only consider frames with enough valid points (>100)
    valid_frame_mask = point_masks[:, 0].sum(dim=[-1, -2]) > 100
    # Number of prediction stages
    n_stages = len(pred_pose_encodings)

    # Get ground truth camera extrinsics and intrinsics
    gt_extrinsics = batch_data['extrinsics']
    gt_intrinsics = batch_data['intrinsics']
    image_hw = batch_data['images'].shape[-2:]

    # Encode ground truth pose to match predicted encoding format
    gt_pose_encoding = extri_intri_to_pose_encoding(
        gt_extrinsics, gt_intrinsics, image_hw, pose_encoding_type=pose_encoding_type
    )

    # Initialize loss accumulators for translation, rotation, focal length
    total_loss_T = total_loss_R = total_loss_FL = 0

    # Compute loss for each prediction stage with temporal weighting
    for stage_idx in range(n_stages):
        # Later stages get higher weight (gamma^0 = 1.0 for final stage)
        stage_weight = gamma ** (n_stages - stage_idx - 1)
        pred_pose_stage = pred_pose_encodings[stage_idx]

        if valid_frame_mask.sum() == 0:
            # If no valid frames, set losses to zero to avoid gradient issues
            loss_T_stage = (pred_pose_stage * 0).mean()
            loss_R_stage = (pred_pose_stage * 0).mean()
            loss_FL_stage = (pred_pose_stage * 0).mean()
        else:
            # Only consider valid frames for loss computation
            loss_T_stage, loss_R_stage, loss_FL_stage = camera_loss_single(
                pred_pose_stage[valid_frame_mask].clone(),
                gt_pose_encoding[valid_frame_mask].clone(),
                loss_type=loss_type
            )
        # Accumulate weighted losses across stages
        total_loss_T += loss_T_stage * stage_weight
        total_loss_R += loss_R_stage * stage_weight
        total_loss_FL += loss_FL_stage * stage_weight

    # Average over all stages
    avg_loss_T = total_loss_T / n_stages
    avg_loss_R = total_loss_R / n_stages
    avg_loss_FL = total_loss_FL / n_stages

    # Compute total weighted camera loss
    total_camera_loss = (
        avg_loss_T * weight_trans +
        avg_loss_R * weight_rot +
        avg_loss_FL * weight_focal
    )

    # Return loss dictionary with individual components
    return {
        "loss_camera": total_camera_loss,
        "loss_T": avg_loss_T,
        "loss_R": avg_loss_R,
        "loss_FL": avg_loss_FL
    }

def camera_loss_single(pred_pose_enc, gt_pose_enc, loss_type="l1"):
    """
    Computes translation, rotation, and focal loss for a batch of pose encodings.
    
    Args:
        pred_pose_enc: (N, D) predicted pose encoding
        gt_pose_enc: (N, D) ground truth pose encoding
        loss_type: "l1" (abs error) or "l2" (euclidean error)
    Returns:
        loss_T: translation loss (mean)
        loss_R: rotation loss (mean)
        loss_FL: focal length/intrinsics loss (mean)
    
    NOTE: The paper uses smooth l1 loss, but we found l1 loss is more stable than smooth l1 and l2 loss.
        So here we use l1 loss.
    """
    if loss_type == "l1":
        # Translation: first 3 dims; Rotation: next 4 (quaternion); Focal/Intrinsics: last dims
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).abs()
        loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).abs()
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).abs()
    elif loss_type == "l2":
        # L2 norm for each component
        loss_T = (pred_pose_enc[..., :3] - gt_pose_enc[..., :3]).norm(dim=-1, keepdim=True)
        loss_R = (pred_pose_enc[..., 3:7] - gt_pose_enc[..., 3:7]).norm(dim=-1)
        loss_FL = (pred_pose_enc[..., 7:] - gt_pose_enc[..., 7:]).norm(dim=-1)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Check/fix numerical issues (nan/inf) for each loss component
    loss_T = check_and_fix_inf_nan(loss_T, "loss_T")
    loss_R = check_and_fix_inf_nan(loss_R, "loss_R")
    loss_FL = check_and_fix_inf_nan(loss_FL, "loss_FL")

    # Clamp outlier translation loss to prevent instability, then average
    loss_T = loss_T.clamp(max=100).mean()
    loss_R = loss_R.mean()
    loss_FL = loss_FL.mean()

    return loss_T, loss_R, loss_FL


def compute_point_loss(predictions, batch, human_mask_list=None, gamma=1.0, alpha=0.2, gradient_loss_fn = None, valid_range=-1, **kwargs):
    """
    Compute point loss.
    
    Args:
        predictions: Dict containing 'world_points' and 'world_points_conf'
        batch: Dict containing ground truth 'world_points' and 'point_masks'
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        gradient_loss_fn: Type of gradient loss to apply
        valid_range: Quantile range for outlier filtering
    """

    pred_points = predictions["pointmaps_variant"] if human_mask_list is None else predictions["pointmaps_mask"] # (B, S, H, W, 3)
    pred_points_conf = predictions["pointmaps_variant_conf"] if human_mask_list is None else predictions["pointmaps_conf_mask"] # (B, S, H, W)
    gt_points = batch['world_points']

    gt_points_mask = batch['point_masks']
    if human_mask_list is not None:
        gt_points = gt_points * human_mask_list.unsqueeze(-1)  # only supervise points where human exists

    if gt_points_mask.sum() < 100:
        # If there are less than 100 valid points, skip this batch
        dummy_loss = (0.0 * pred_points).mean()
        loss_dict = {f"loss_conf_point_variant": dummy_loss,
                    f"loss_reg_point_variant": dummy_loss,
                    f"loss_grad_point_variant": dummy_loss,}
        return loss_dict
    
    # Compute confidence-weighted regression loss with optional gradient loss
    loss_conf, loss_grad, loss_reg = regression_loss(pred_points, gt_points, gt_points_mask, conf=pred_points_conf,
                                             gradient_loss_fn=gradient_loss_fn, gamma=gamma, alpha=alpha, valid_range=valid_range)
    loss_grad = loss_grad * 0.0
    loss_dict = {
        f"loss_conf_point_variant": loss_conf,
        f"loss_reg_point_variant": loss_reg,
        f"loss_grad_point_variant": loss_grad,
    }
    
    return loss_dict


def compute_point_dynamic_loss(predictions, batch, gamma=1.0, alpha=0.2, gradient_loss_fn = None, valid_range=-1, min_pixels=100, eps=1e-6, **kwargs):
    """
    Compute point loss.
    
    Args:
        predictions: Dict containing 'world_points' and 'world_points_conf'
        batch: Dict containing ground truth 'world_points' and 'point_masks'
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        gradient_loss_fn: Type of gradient loss to apply
        valid_range: Quantile range for outlier filtering
    """

    pred_points  = predictions["pointmaps_invariant"] # (B, S, S, H, W, 3)
    pred_points = torch.stack(pred_points, dim=1)  # (B, S, S, H, W, 3)
    pred_points_conf = predictions["pointmaps_invariant_conf"] # (B, S, S, H, W)
    pred_points_conf = torch.stack(pred_points_conf, dim=1)  # (B, S, S, H, W)

    gt_points = batch['track_p3d'] # (B, S, S, H, W, 3)
    static_mask = batch['static_mask'] # (B, S, H, W)
    dynamic_mask = batch['dynamic_mask'] # (B, S, H, W)
    static_mask = static_mask.unsqueeze(2).expand(-1, -1, pred_points.shape[2], -1, -1)  # (B, S, H, W)
    dynamic_mask = dynamic_mask.unsqueeze(2).expand(-1, -1, pred_points.shape[2], -1, -1)  # (B, S, H, W)
    # gt_points_mask:  10 torch.Size([4, 518, 518])

    B, S, _, H, W, _ = pred_points.shape

    loss_reg_list = []
    loss_conf_list = []
    loss_grad_list = []
    
    for b in range(B):
        gt_points_b = gt_points[b]
        static_mask_b = static_mask[b]
        dynamic_mask_b = dynamic_mask[b]
        pred_points_b = pred_points[b]
        pred_points_conf_b = pred_points_conf[b]

        # gt_points_b:  torch.Size([3, 3, 518, 518, 3])                                                                                                     
        # mask_b:  torch.Size([3, 3, 518, 518])                                                                                                             
        # pred_points_b:  torch.Size([3, 3, 518, 518, 3])                                                                                                   
        # pred_points_conf_b:  torch.Size([3, 3, 518, 518])
        
        num_dynamic_pixels = dynamic_mask_b.sum()
        
        if num_dynamic_pixels < min_pixels or static_mask_b.sum() < min_pixels:
            dummy = (0.0 * pred_points[b][0]).mean()
            loss_reg_list.append(dummy)
            loss_conf_list.append(dummy)
            loss_grad_list.append(dummy)
            continue
        
        # total_pixels = dynamic_mask_b.numel()
        # dynamic_weight = (total_pixels / (num_dynamic_pixels + eps)).clamp(min=0.5, max=10).detach()
        
        loss_reg_dynamic = (torch.norm((pred_points_b - gt_points_b)) * dynamic_mask_b.unsqueeze(-1)) / (dynamic_mask_b.sum() + eps)
        loss_reg_static = (torch.norm((pred_points_b - gt_points_b)) * static_mask_b.unsqueeze(-1)) / ((static_mask_b).sum() + eps)
        loss_reg_dynamic = check_and_fix_inf_nan(loss_reg_dynamic, "loss_reg_dynamic")
        loss_reg_static = check_and_fix_inf_nan(loss_reg_static, "loss_reg_static")
        
        loss_reg = loss_reg_dynamic.mean() + loss_reg_static.mean()
        
        loss_conf_dynamic = gamma * ((torch.norm((pred_points_b - gt_points_b)) * pred_points_conf_b) - alpha * torch.log(pred_points_conf_b))[dynamic_mask_b] / (dynamic_mask_b.sum() + eps)
        loss_conf_static = gamma * ((torch.norm((pred_points_b - gt_points_b)) * pred_points_conf_b) - alpha * torch.log(pred_points_conf_b))[static_mask_b] / (static_mask_b.sum() + eps)
        loss_conf_dynamic = check_and_fix_inf_nan(loss_conf_dynamic, "loss_conf_dynamic")
        loss_conf_static = check_and_fix_inf_nan(loss_conf_static, "loss_conf_static")
        # print(f"device {pred_points.device}, loss_conf_dynamic: {loss_conf_dynamic.mean().item()}, loss_conf_static: {loss_conf_static.mean().item()}")
        loss_conf = loss_conf_dynamic.mean() + loss_conf_static.mean()
        
        loss_reg_list.append(loss_reg)
        loss_conf_list.append(loss_conf)
        # loss_grad_list.append(torch.stack(loss_grad_each_batch).mean())

    loss_reg = torch.stack(loss_reg_list).mean()
    loss_conf = torch.stack(loss_conf_list).mean()
    # loss_grad = torch.stack(loss_grad_list).mean()
    loss_grad = pred_points[0].mean() * 0.0

    loss_dict = {
        f"loss_conf_point_invariant": loss_conf,
        f"loss_reg_point_invariant": loss_reg,
        f"loss_grad_point_invariant": loss_grad,
    }
    
    return loss_dict

def regression_loss(pred, gt, mask, conf=None, gradient_loss_fn=None, gamma=1.0, alpha=0.2, valid_range=-1):

    """
    Core regression loss function with confidence weighting and optional gradient loss.
    
    Computes:
    1. gamma * ||pred - gt||^2 * conf - alpha * log(conf)
    2. Optional gradient loss
    
    Args:
        pred: (B, S, H, W, C) predicted values
        gt: (B, S, H, W, C) ground truth values
        mask: (B, S, H, W) valid pixel mask
        conf: (B, S, H, W) confidence weights (optional)
        gradient_loss_fn: Type of gradient loss ("normal", "grad", etc.)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
        valid_range: Quantile range for outlier filtering
    
    Returns:
        loss_conf: Confidence-weighted loss
        loss_grad: Gradient loss (0 if not specified)
        loss_reg: Regular L2 loss
    """
    bb, ss, hh, ww, nc = pred.shape

    # Compute L2 distance between predicted and ground truth points
    loss_reg = torch.norm(gt[mask] - pred[mask], dim=-1)
    # loss_reg = ((gt[mask] - pred[mask]) ** 2).mean(dim=-1)
    loss_reg = check_and_fix_inf_nan(loss_reg, "loss_reg")

    # Confidence-weighted loss: gamma * loss * conf - alpha * log(conf)
    # This encourages the model to be confident on easy examples and less confident on hard ones
    loss_conf = gamma * loss_reg * conf[mask] - alpha * torch.log(conf[mask])
    loss_conf = check_and_fix_inf_nan(loss_conf, "loss_conf")

    # print("gradient_loss_fn: ", gradient_loss_fn)
    # if gradient_loss_fn == "None":
    #     print("gt: ", gt.shape)
    #     print("pred: ", pred.shape)
    #     print("mask: ", mask.shape)
    #     # save loss_reg to a file for debugging
    #     torch.save(loss_conf, "debug_loss_conf.pth")
    #     torch.save(loss_reg, "debug_loss_reg.pth")
    #     torch.save(pred[mask], "pred_debug.pth")
    #     torch.save(gt, "gt.pth")
    #     torch.save(mask, "mask_debug.pth")
        
    #     # gt[mask] and pred[mask] is a (N, 3) point cloud
    #     gt_points = gt[mask].detach().cpu().numpy()
    #     pred_points = pred[mask].detach().cpu().numpy()
    #     # save_pcl("gt_points.ply", gt_points)
    #     # save_pcl("pred_pcd.ply", pred_points)


    
    # Initialize gradient loss
    loss_grad = 0

    # Prepare confidence for gradient loss if needed
    if "conf" in gradient_loss_fn:
        to_feed_conf = conf.reshape(bb*ss, hh, ww)
    else:
        to_feed_conf = None

    # Compute gradient loss if specified for spatial smoothness
    if "normal" in gradient_loss_fn:
        # Surface normal-based gradient loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=normal_loss,
            scales=3,
            conf=to_feed_conf,
        )
    elif "grad" in gradient_loss_fn:
        # Standard gradient-based loss
        loss_grad = gradient_loss_multi_scale_wrapper(
            pred.reshape(bb*ss, hh, ww, nc),
            gt.reshape(bb*ss, hh, ww, nc),
            mask.reshape(bb*ss, hh, ww),
            gradient_loss_fn=gradient_loss,
            conf=to_feed_conf,
        )
    else:
        loss_grad = (0.0 * pred).mean()

    # Process confidence-weighted loss
    if loss_conf.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range>0:
            loss_conf = filter_by_quantile(loss_conf, valid_range)

        loss_conf = check_and_fix_inf_nan(loss_conf, f"loss_conf_depth")
        loss_conf = loss_conf.mean()
    else:
        loss_conf = (0.0 * pred).mean()

    # Process regular regression loss
    if loss_reg.numel() > 0:
        # Filter out outliers using quantile-based thresholding
        if valid_range>0:
            loss_reg = filter_by_quantile(loss_reg, valid_range)

        loss_reg = check_and_fix_inf_nan(loss_reg, f"loss_reg_depth")
        loss_reg = loss_reg.mean()
    else:
        loss_reg = (0.0 * pred).mean()

    # loss_conf = (0.0 * pred).mean()
    # loss_grad = (0.0 * pred).mean()

    return loss_conf, loss_grad, loss_reg


def gradient_loss_multi_scale_wrapper(prediction, target, mask, scales=4, gradient_loss_fn = None, conf=None):
    """
    Multi-scale gradient loss wrapper. Applies gradient loss at multiple scales by subsampling the input.
    This helps capture both fine and coarse spatial structures.
    
    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values  
        mask: (B, H, W) valid pixel mask
        scales: Number of scales to use
        gradient_loss_fn: Gradient loss function to apply
        conf: (B, H, W) confidence weights (optional)
    """
    total = 0
    for scale in range(scales):
        step = pow(2, scale)  # Subsample by 2^scale

        total += gradient_loss_fn(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
            conf=conf[:, ::step, ::step] if conf is not None else None
        )

    total = total / scales
    return total


def normal_loss(prediction, target, mask, cos_eps=1e-8, conf=None, gamma=1.0, alpha=0.2):
    """
    Surface normal-based loss for geometric consistency.
    
    Computes surface normals from 3D point maps using cross products of neighboring points,
    then measures the angle between predicted and ground truth normals.
    
    Args:
        prediction: (B, H, W, 3) predicted 3D coordinates/points
        target: (B, H, W, 3) ground-truth 3D coordinates/points
        mask: (B, H, W) valid pixel mask
        cos_eps: Epsilon for numerical stability in cosine computation
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Convert point maps to surface normals using cross products
    pred_normals, pred_valids = point_map_to_normal(prediction, mask, eps=cos_eps)
    gt_normals,   gt_valids   = point_map_to_normal(target,     mask, eps=cos_eps)

    # Only consider regions where both predicted and GT normals are valid
    all_valid = pred_valids & gt_valids  # shape: (4, B, H, W)

    # Early return if not enough valid points
    divisor = torch.sum(all_valid)
    if divisor < 10:
        return 0

    # Extract valid normals
    pred_normals = pred_normals[all_valid].clone()
    gt_normals = gt_normals[all_valid].clone()

    # Compute cosine similarity between corresponding normals
    dot = torch.sum(pred_normals * gt_normals, dim=-1)

    # Clamp dot product to [-1, 1] for numerical stability
    dot = torch.clamp(dot, -1 + cos_eps, 1 - cos_eps)

    # Compute loss as 1 - cos(theta), instead of arccos(dot) for numerical stability
    loss = 1 - dot

    # Return mean loss if we have enough valid points
    if loss.numel() < 10:
        return 0
    else:
        loss = check_and_fix_inf_nan(loss, "normal_loss")

        if conf is not None:
            # Apply confidence weighting
            conf = conf[None, ...].expand(4, -1, -1, -1)
            conf = conf[all_valid].clone()

            loss = gamma * loss * conf - alpha * torch.log(conf)
            return loss.mean()
        else:
            return loss.mean()


def gradient_loss(prediction, target, mask, conf=None, gamma=1.0, alpha=0.2):
    """
    Gradient-based loss. Computes the L1 difference between adjacent pixels in x and y directions.
    
    Args:
        prediction: (B, H, W, C) predicted values
        target: (B, H, W, C) ground truth values
        mask: (B, H, W) valid pixel mask
        conf: (B, H, W) confidence weights (optional)
        gamma: Weight for confidence loss
        alpha: Weight for confidence regularization
    """
    # Expand mask to match prediction channels
    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])
    M = torch.sum(mask, (1, 2, 3))

    # Compute difference between prediction and target
    diff = prediction - target
    diff = torch.mul(mask, diff)

    # Compute gradients in x direction (horizontal)
    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    # Compute gradients in y direction (vertical)
    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    # Clamp gradients to prevent outliers
    grad_x = grad_x.clamp(max=100)
    grad_y = grad_y.clamp(max=100)

    # Apply confidence weighting if provided
    if conf is not None:
        conf = conf[..., None].expand(-1, -1, -1, prediction.shape[-1])
        conf_x = conf[:, :, 1:]
        conf_y = conf[:, 1:, :]

        grad_x = gamma * grad_x * conf_x - alpha * torch.log(conf_x)
        grad_y = gamma * grad_y * conf_y - alpha * torch.log(conf_y)

    # Sum gradients and normalize by number of valid pixels
    grad_loss = torch.sum(grad_x, (1, 2, 3)) + torch.sum(grad_y, (1, 2, 3))
    divisor = torch.sum(M)

    if divisor == 0:
        return 0
    else:
        grad_loss = torch.sum(grad_loss) / divisor

    return grad_loss


def point_map_to_normal(point_map, mask, eps=1e-6):
    """
    Convert 3D point map to surface normal vectors using cross products.
    
    Computes normals by taking cross products of neighboring point differences.
    Uses 4 different cross-product directions for robustness.
    
    Args:
        point_map: (B, H, W, 3) 3D points laid out in a 2D grid
        mask: (B, H, W) valid pixels (bool)
        eps: Epsilon for numerical stability in normalization
    
    Returns:
        normals: (4, B, H, W, 3) normal vectors for each of the 4 cross-product directions
        valids: (4, B, H, W) corresponding valid masks
    """
    with torch.cuda.amp.autocast(enabled=False):
        # Pad inputs to avoid boundary issues
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode='constant', value=0)
        pts = F.pad(point_map.permute(0, 3, 1, 2), (1,1,1,1), mode='constant', value=0).permute(0, 2, 3, 1)

        # Get neighboring points for each pixel
        center = pts[:, 1:-1, 1:-1, :]   # B,H,W,3
        up     = pts[:, :-2,  1:-1, :]
        left   = pts[:, 1:-1, :-2 , :]
        down   = pts[:, 2:,   1:-1, :]
        right  = pts[:, 1:-1, 2:,   :]

        # Compute direction vectors from center to neighbors
        up_dir    = up    - center
        left_dir  = left  - center
        down_dir  = down  - center
        right_dir = right - center

        # Compute four cross products for different normal directions
        n1 = torch.cross(up_dir,   left_dir,  dim=-1)  # up x left
        n2 = torch.cross(left_dir, down_dir,  dim=-1)  # left x down
        n3 = torch.cross(down_dir, right_dir, dim=-1)  # down x right
        n4 = torch.cross(right_dir,up_dir,    dim=-1)  # right x up

        # Validity masks - require both direction pixels to be valid
        v1 = padded_mask[:, :-2,  1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, :-2]
        v2 = padded_mask[:, 1:-1, :-2 ] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 2:,   1:-1]
        v3 = padded_mask[:, 2:,   1:-1] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, 1:-1, 2:]
        v4 = padded_mask[:, 1:-1, 2:  ] & padded_mask[:, 1:-1, 1:-1] & padded_mask[:, :-2,  1:-1]

        # Stack normals and validity masks
        normals = torch.stack([n1, n2, n3, n4], dim=0)  # shape [4, B, H, W, 3]
        valids  = torch.stack([v1, v2, v3, v4], dim=0)  # shape [4, B, H, W]

        # Normalize normal vectors
        normals = F.normalize(normals, p=2, dim=-1, eps=eps)

    return normals, valids


def filter_by_quantile(loss_tensor, valid_range, min_elements=1000, hard_max=100):
    """
    Filter loss tensor by keeping only values below a certain quantile threshold.
    
    This helps remove outliers that could destabilize training.
    
    Args:
        loss_tensor: Tensor containing loss values
        valid_range: Float between 0 and 1 indicating the quantile threshold
        min_elements: Minimum number of elements required to apply filtering
        hard_max: Maximum allowed value for any individual loss
    
    Returns:
        Filtered and clamped loss tensor
    """
    if loss_tensor.numel() <= min_elements:
        # Too few elements, just return as-is
        return loss_tensor

    # Randomly sample if tensor is too large to avoid memory issues
    if loss_tensor.numel() > 100000000:
        # Flatten and randomly select 1M elements
        indices = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[:1_000_000]
        loss_tensor = loss_tensor.view(-1)[indices]

    # First clamp individual values to prevent extreme outliers
    loss_tensor = loss_tensor.clamp(max=hard_max)

    # Compute quantile threshold
    quantile_thresh = torch_quantile(loss_tensor.detach(), valid_range)
    quantile_thresh = min(quantile_thresh, hard_max)

    # Apply quantile filtering if enough elements remain
    quantile_mask = loss_tensor < quantile_thresh
    if quantile_mask.sum() > min_elements:
        return loss_tensor[quantile_mask]
    return loss_tensor


def torch_quantile(
    input,
    q,
    dim = None,
    keepdim: bool = False,
    *,
    interpolation: str = "nearest",
    out: torch.Tensor = None,
) -> torch.Tensor:
    """Better torch.quantile for one SCALAR quantile.

    Using torch.kthvalue. Better than torch.quantile because:
        - No 2**24 input size limit (pytorch/issues/67592),
        - Much faster, at least on big input sizes.

    Arguments:
        input (torch.Tensor): See torch.quantile.
        q (float): See torch.quantile. Supports only scalar input
            currently.
        dim (int | None): See torch.quantile.
        keepdim (bool): See torch.quantile. Supports only False
            currently.
        interpolation: {"nearest", "lower", "higher"}
            See torch.quantile.
        out (torch.Tensor | None): See torch.quantile. Supports only
            None currently.
    """
    # https://github.com/pytorch/pytorch/issues/64947
    # Sanitization: q
    try:
        q = float(q)
        assert 0 <= q <= 1
    except Exception:
        raise ValueError(f"Only scalar input 0<=q<=1 is currently supported (got {q})!")

    # Handle dim=None case
    if dim_was_none := dim is None:
        dim = 0
        input = input.reshape((-1,) + (1,) * (input.ndim - 1))

    # Set interpolation method
    if interpolation == "nearest":
        inter = round
    elif interpolation == "lower":
        inter = floor
    elif interpolation == "higher":
        inter = ceil
    else:
        raise ValueError(
            "Supported interpolations currently are {'nearest', 'lower', 'higher'} "
            f"(got '{interpolation}')!"
        )

    # Validate out parameter
    if out is not None:
        raise ValueError(f"Only None value is currently supported for out (got {out})!")

    # Compute k-th value
    k = inter(q * (input.shape[dim] - 1)) + 1
    out = torch.kthvalue(input, k, dim, keepdim=True, out=out)[0]

    # Handle keepdim and dim=None cases
    if keepdim:
        return out
    if dim_was_none:
        return out.squeeze()
    else:
        return out.squeeze(dim)

    return out


########################################################################################
########################################################################################

# Dirty code for tracking loss:

########################################################################################
########################################################################################

'''
def _compute_losses(self, coord_preds, vis_scores, conf_scores, batch):
    """Compute tracking losses using sequence_loss"""
    gt_tracks = batch["tracks"]  # B, S, N, 2
    gt_track_vis_mask = batch["track_vis_mask"]  # B, S, N

    # if self.training and hasattr(self, "train_query_points"):
    train_query_points = coord_preds[-1].shape[2]
    gt_tracks = gt_tracks[:, :, :train_query_points]
    gt_tracks = check_and_fix_inf_nan(gt_tracks, "gt_tracks", hard_max=None)

    gt_track_vis_mask = gt_track_vis_mask[:, :, :train_query_points]

    # Create validity mask that filters out tracks not visible in first frame
    valids = torch.ones_like(gt_track_vis_mask)
    mask = gt_track_vis_mask[:, 0, :] == True
    valids = valids * mask.unsqueeze(1)



    if not valids.any():
        print("No valid tracks found in first frame")
        print("seq_name: ", batch["seq_name"])
        print("ids: ", batch["ids"])
        print("time: ", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))

        dummy_coord = coord_preds[0].mean() * 0          # keeps graph & grads
        dummy_vis = vis_scores.mean() * 0
        if conf_scores is not None:
            dummy_conf = conf_scores.mean() * 0
        else:
            dummy_conf = 0
        return dummy_coord, dummy_vis, dummy_conf                # three scalar zeros


    # Compute tracking loss using sequence_loss
    track_loss = sequence_loss(
        flow_preds=coord_preds,
        flow_gt=gt_tracks,
        vis=gt_track_vis_mask,
        valids=valids,
        **self.loss_kwargs
    )

    vis_loss = F.binary_cross_entropy_with_logits(vis_scores[valids], gt_track_vis_mask[valids].float())

    vis_loss = check_and_fix_inf_nan(vis_loss, "vis_loss", hard_max=None)


    # within 3 pixels
    if conf_scores is not None:
        gt_conf_mask = (gt_tracks - coord_preds[-1]).norm(dim=-1) < 3
        conf_loss = F.binary_cross_entropy_with_logits(conf_scores[valids], gt_conf_mask[valids].float())
        conf_loss = check_and_fix_inf_nan(conf_loss, "conf_loss", hard_max=None)
    else:
        conf_loss = 0

    return track_loss, vis_loss, conf_loss



def reduce_masked_mean(x, mask, dim=None, keepdim=False):
    for a, b in zip(x.size(), mask.size()):
        assert a == b
    prod = x * mask

    if dim is None:
        numer = torch.sum(prod)
        denom = torch.sum(mask)
    else:
        numer = torch.sum(prod, dim=dim, keepdim=keepdim)
        denom = torch.sum(mask, dim=dim, keepdim=keepdim)

    mean = numer / denom.clamp(min=1)
    mean = torch.where(denom > 0,
                       mean,
                       torch.zeros_like(mean))
    return mean


def sequence_loss(flow_preds, flow_gt, vis, valids, gamma=0.8, vis_aware=False, huber=False, delta=10, vis_aware_w=0.1, **kwargs):
    """Loss function defined over sequence of flow predictions"""
    B, S, N, D = flow_gt.shape
    assert D == 2
    B, S1, N = vis.shape
    B, S2, N = valids.shape
    assert S == S1
    assert S == S2
    n_predictions = len(flow_preds)
    flow_loss = 0.0

    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        flow_pred = flow_preds[i]

        i_loss = (flow_pred - flow_gt).abs()  # B, S, N, 2
        i_loss = check_and_fix_inf_nan(i_loss, f"i_loss_iter_{i}", hard_max=None)

        i_loss = torch.mean(i_loss, dim=3) # B, S, N

        # Combine valids and vis for per-frame valid masking.
        combined_mask = torch.logical_and(valids, vis)

        num_valid_points = combined_mask.sum()

        if vis_aware:
            combined_mask = combined_mask.float() * (1.0 + vis_aware_w)  # Add, don't add to the mask itself.
            flow_loss += i_weight * reduce_masked_mean(i_loss, combined_mask)
        else:
            if num_valid_points > 2:
                i_loss = i_loss[combined_mask]
                flow_loss += i_weight * i_loss.mean()
            else:
                i_loss = check_and_fix_inf_nan(i_loss, f"i_loss_iter_safe_check_{i}", hard_max=None)
                flow_loss += 0 * i_loss.mean()

    # Avoid division by zero if n_predictions is 0 (though it shouldn't be).
    if n_predictions > 0:
        flow_loss = flow_loss / n_predictions

    return flow_loss
'''


