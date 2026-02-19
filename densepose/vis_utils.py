import torch
import cv2
import numpy as np
import os
import sys
sys.path.append('/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR')
from densepose.smplx_utils import visualize_smplx_overlay, create_smplx_model, visualize_full, get_smplx_mesh
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
root_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_09_only_variant_with_smplx"
smplx_vis = os.listdir(os.path.join(root_path, "smplx_vis"))
print(smplx_vis)
smplx_models_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/BEDLAM/data_processing/bedlam_data/body_models/smplx_neutral_head/models_lockedhead/smplx"
smplx_models = create_smplx_model(smplx_models_path)
for model in smplx_models.values():
    model.to(device)
os.makedirs(f"{root_path}/smplx_overlay", exist_ok=True)
for file in smplx_vis:
    if file.endswith(".pt"):
        data = torch.load(os.path.join(root_path, "smplx_vis", file))
        gt_smplx_params = data["gt_smplx_params"].to(device)
        pred_smplx_params = data["pred_smplx_params"].to(device)
        intrinsic = data["intrinsic"].to(device)
        rbg_images = data["rgb_images"].to(device)
        B, S, D = gt_smplx_params.shape

        for i in range(S):
            verts, faces = get_smplx_mesh(gt_smplx_params[0, i].unsqueeze(0), "neutral", smplx_models)
            print("verts: ", verts.mean(0))
            verts_np = verts.detach().float().cpu().numpy().astype(np.float64)
            color_np = np.ones_like(verts_np)
            rbg_images_each = rbg_images[0, i].permute(1, 2, 0).float().cpu().numpy()
            # image, verts, faces, focal_length
            smplx_overlay = visualize_full(rbg_images_each, verts_np, faces, intrinsic[0, i, 0, 0].item())
            # smplx_overlay = visualize_smplx_overlay(gt_smplx_params[0, i], rbg_images[0, i].permute(1, 2, 0), intrinsic[0, i], smplx_models)
            smplx_overlay = (smplx_overlay * 255).clip(0, 255).astype(np.uint8)
            print("smplx_overlay: ", smplx_overlay.shape)
            ok = cv2.imwrite(f"{root_path}/smplx_overlay/smplx_overlay_{file.replace('.pt', '.png')}", smplx_overlay)
            print("Saved smplx overlay: ", ok)