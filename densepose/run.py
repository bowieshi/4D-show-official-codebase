import os

import cv2

# import tile_render
import numpy as np
import torch
from PIL import Image

from densepose import tile_render

TILE = 16


def alloc_workspace(B, res, Kmax, device="cuda"):
    tiles_x, tiles_y, T = tile_render.get_tiles_xy(res, TILE)

    # CUB temp：要能 cover max(T, B)
    tmp_T = tile_render.get_cub_temp_bytes(T)
    tmp_B = tile_render.get_cub_temp_bytes(B)
    tmp = max(tmp_T, tmp_B)

    ws = {
        "tile_cnt": torch.empty((B, T), device=device, dtype=torch.int32),
        "tile_off": torch.empty((B, T), device=device, dtype=torch.int32),
        "tile_wptr": torch.empty((B, T), device=device, dtype=torch.int32),
        "tile_tris": torch.empty((Kmax,), device=device, dtype=torch.int32),
        "batch_tot": torch.empty((B,), device=device, dtype=torch.int32),
        "batch_base": torch.empty((B,), device=device, dtype=torch.int32),
        "cub_tmp": torch.empty((tmp,), device=device, dtype=torch.uint8),
        "tiles_x": tiles_x,
        "tiles_y": tiles_y,
        "T": T,
        "cub_bytes": tmp,
    }
    return ws


def alloc_outputs(B, res, device="cuda"):
    front_d = torch.empty((B, res, res), device=device, dtype=torch.float32)
    back_d = torch.empty((B, res, res), device=device, dtype=torch.float32)
    front_c = torch.empty((B, res, res, 3), device=device, dtype=torch.float32)
    back_c = torch.empty((B, res, res, 3), device=device, dtype=torch.float32)
    front_fid = torch.empty((B, res, res), device=device, dtype=torch.int32).fill_(-1)
    back_fid = torch.empty((B, res, res), device=device, dtype=torch.int32).fill_(-1)
    front_bary = torch.empty((B, res, res, 3), device=device, dtype=torch.float32)
    back_bary = torch.empty((B, res, res, 3), device=device, dtype=torch.float32)
    return front_d, back_d, front_c, back_c, front_fid, back_fid, front_bary, back_bary


def camera_to_ndc_square(
    vertices,
    K,
    image_size,  # (H, W)
    eps=1e-6,
    flip_y=False,
):
    """
    vertices: (B, V, 3) in camera coordinates
    K: (B, 3, 3)
    image_size: (H, W)
    Returns: (B, V, 3) NDC in [-1, 1]^2 square
    """

    H, W = image_size
    S = max(H, W)

    fx = K[:, 0, 0].unsqueeze(1)
    fy = K[:, 1, 1].unsqueeze(1)
    cx = K[:, 0, 2].unsqueeze(1)
    cy = K[:, 1, 2].unsqueeze(1)

    X, Y, Z = vertices.unbind(-1)
    Z = Z.clamp(min=eps)

    # Camera → pixel
    u = fx * X / Z + cx
    v = fy * Y / Z + cy

    # Pixel → square NDC
    x_ndc = 2.0 * (u - W * 0.5) / S
    y_ndc = 2.0 * (v - H * 0.5) / S

    if flip_y:
        y_ndc = -y_ndc

    return torch.stack([x_ndc, y_ndc, Z], dim=-1)


def center_crop_front_c(front_c, image_size):
    """
    front_c: (B, res, res, 3)
    image_size: (height, width)
    """
    B, Hc, Wc, C = front_c.shape
    h, w = image_size

    assert C == 3
    assert h <= Hc and w <= Wc, "Crop size must be <= front_c size"

    y0 = (Hc - h) // 2
    x0 = (Wc - w) // 2
    y1 = y0 + h
    x1 = x0 + w

    return front_c[:, y0:y1, x0:x1, :]


def get_smplx_vertices(poses, betas, trans, gender,openpose_smplx=True, model_male=None, model_female=None, model_neutral=None):

    if gender == 'male':
        model_out = model_male(betas=betas.float(),
                              global_orient=poses[:, :3].float(),
                              body_pose=poses[:, 3:66].float(),
                              left_hand_pose=poses[:, 75:120].float(),
                              right_hand_pose=poses[:, 120:165].float(),
                              jaw_pose=poses[:, 66:69].float(),
                              leye_pose=poses[:, 69:72].float(),
                              reye_pose=poses[:, 72:75].float(),
                              transl=trans, 
                              expression=torch.zeros(betas.shape[0], 10).to(betas.device).float(),
                              openpose_smplx=openpose_smplx)
# from psbody.mesh import Mesh
    elif gender == 'female':
        model_out = model_female(betas=betas.float(),
                              global_orient=poses[:, :3].float(),
                              body_pose=poses[:, 3:66].float(),
                              left_hand_pose=poses[:, 75:120].float(),
                              right_hand_pose=poses[:, 120:165].float(),
                              jaw_pose=poses[:, 66:69].float(),
                              leye_pose=poses[:, 69:72].float(),
                              reye_pose=poses[:, 72:75].float(),
                              transl=trans,
                              expression=torch.zeros(betas.shape[0], 10).to(betas.device).float(),
                              openpose_smplx=openpose_smplx)
    elif gender == 'neutral':
        model_out = model_neutral(betas=betas.float(),
                              global_orient=poses[:, :3].float(),
                              body_pose=poses[:, 3:66].float(),
                              left_hand_pose=poses[:, 75:120].float(),
                              right_hand_pose=poses[:, 120:165].float(),
                              jaw_pose=poses[:, 66:69].float(),
                              leye_pose=poses[:, 69:72].float(),
                              reye_pose=poses[:, 72:75].float(),
                              transl=trans,
                              expression=torch.zeros(betas.shape[0], 10).to(betas.device).float(),
                              openpose_smplx=openpose_smplx)
    else:
        print('Please provide gender as male or female')
    return model_out.vertices, model_out.joints


def render_densepose(
    smplx_params_list,
    human_mask_list, 
    extrinsics, 
    intrinsics,
    image_size,
    densepose_rgb,
    smplx_models,
    device,
    res=518
):
    # smplx_params_list: B * [H, S, 184]
    # gender_list: B * [H]
    # extrinsics: torch.Size([B, S, 3, 4])
    # intrinsics: torch.Size([B, S, 3, 3])
    # human_mask_list: B * [H, S, H, W]
    smplx_params_list = [each.to(device) for each in smplx_params_list]
    human_mask_list = [each.to(device) for each in human_mask_list]
    extrinsics = extrinsics.to(device)
    intrinsics = intrinsics.to(device)

    B, S = intrinsics.shape[:2]
    human_cnt = [len(each) for each in smplx_params_list]
    N_h = sum(human_cnt)
    smplx_params_list_compact = torch.concat(smplx_params_list, dim=0) # (N_h, S, 184)
    extrinsics_expand = torch.concat([extrinsics[i].unsqueeze(0).expand(human_cnt[i], *extrinsics.shape[1:]) for i in range(len(human_cnt))], dim=0)
    # extrinsics_expand: (N_h, S, 3 ,4)
    intrinsics_expand = torch.concat([intrinsics[i].unsqueeze(0).expand(human_cnt[i], *intrinsics.shape[1:]) for i in range(len(human_cnt))], dim=0)
    # intrinsics_expand: (N_h, S, 3 ,4)
    human_mask_list_compact = torch.concat(human_mask_list, dim=0)  # (N_h, S, res, res)
    
    index = {}

    densepose_rgb = torch.tensor(densepose_rgb, dtype=torch.float32).to(device)
    for key in smplx_models.keys():
        smplx_models[key] = smplx_models[key].to(device)
    
    smplx_params_list_compact = torch.as_tensor(smplx_params_list_compact, dtype=torch.float32, device=device).contiguous()
    extrinsics_expand = torch.as_tensor(extrinsics_expand, dtype=torch.float32, device=device).contiguous()
    intrinsics_expand = torch.as_tensor(intrinsics_expand, dtype=torch.float32, device=device).contiguous()

    poses, transl, betas = (
        smplx_params_list_compact[:, :, :165].reshape(*smplx_params_list_compact.shape[:2], 55, 3),
        smplx_params_list_compact[:, :, 165:168].reshape(*smplx_params_list_compact.shape[:2], 3),
        smplx_params_list_compact[:, :, 168:184].reshape(*smplx_params_list_compact.shape[:2], 16)
    )
    verts_w, joints_w = get_smplx_vertices(
        poses.reshape(-1, 165), 
        betas.reshape(-1, 16), 
        transl.reshape(-1, 3), 
        "neutral", 
        openpose_smplx=False, 
        **smplx_models
    )

    # verts_w torch.Size([N_h, 10475, 3])
    ones = torch.ones(verts_w.shape[:-1] + (1,), dtype=verts_w.dtype).to(device)
    verts_w_homo = torch.concatenate([verts_w, ones], axis=-1)
    # verts_w_homo torch.Size([N_h, 10475, 4])
    bottom = torch.tensor([0, 0, 0, 1], dtype=extrinsics_expand.dtype, device=extrinsics_expand.device).view(1, 1, 1, 4) # (1,1,1,4)
    bottom = bottom.expand(N_h, S, 1, 4)
    extrinsics_expand = torch.cat([extrinsics_expand, bottom], dim=2)   # (B, S, 4, 4)
    verts_c_homo = (extrinsics_expand.reshape(-1, 4, 4).unsqueeze(1) @ verts_w_homo.unsqueeze(-1)).squeeze(-1)
    verts_c = verts_c_homo[:, :, :3]
    
    # from densepose.smplx_utils import render_mesh_open3d
    # rgb, depth = render_mesh_open3d(
    #     verts=verts_w[0].detach().cpu().numpy(),
    #     faces=smplx_models["model_neutral"].faces,
    #     color=None, 
    #     extrinsic=extrinsics_expand.reshape(-1, 4, 4)[0].detach().cpu().numpy(),
    #     intrinsic=intrinsics_expand.reshape(-1, 3, 3)[0].detach().cpu().numpy(),
    #     res=(518, 518),
    # )
    # os.makedirs("output/open3d", exist_ok=True)
    # cv2.imwrite(f"output/open3d/{1}.png", rgb)

    faces = smplx_models["model_neutral"].faces

    faces = torch.as_tensor(faces, dtype=torch.long, device=device).contiguous()
    faces_flat = faces.reshape(-1)  # (M*3,)

    verts_ndc = camera_to_ndc_square(verts_c, intrinsics_expand.reshape(-1, 3, 3), image_size, flip_y=True)

    B = verts_ndc.shape[0]
    M = faces.shape[0]
    # v = verts_ndc[:, faces, :].contiguous().to("cuda")
    v = verts_ndc.index_select(1, faces_flat)
    v = v.view(B, faces.shape[0], 3, 3).contiguous()

    # vc = colors[faces, :].contiguous().to("cuda")
    vc = densepose_rgb.index_select(0, faces_flat)
    vc = vc.view(1, faces.shape[0], 3, 3)
    vc = vc.expand(B, -1, -1, -1).contiguous()

    front_d, back_d, front_c, back_c, front_fid, back_fid, front_bary, back_bary = alloc_outputs(B, res, device=device)
    ws = alloc_workspace(B, res, Kmax=B * M * 8, device=device)

    tile_render.static_render_out(
        v, vc, res,
        ws["tile_cnt"], ws["tile_off"], ws["tile_wptr"], ws["tile_tris"], ws["batch_tot"], ws["batch_base"], ws["cub_tmp"],
        front_d, back_d, front_c, back_c, front_fid, back_fid, front_bary, back_bary
    )
    front_c = torch.flip(front_c, dims=[-1])
    front_c = center_crop_front_c(front_c, image_size)

    B, R, _ = front_fid.shape
    N_h = B // S
    Nv = verts_c.shape[1]
    verts_c = verts_c.reshape(N_h, S, Nv, 3)
    # verts_c: ([40, 10475, 3])
    # front_fid:  torch.Size([40, 518, 518])
    # front_bary:  torch.Size([40, 518, 518, 3])

    # (M, 3) -> (1, M, 3) for broadcast
    faces_exp = faces[None]

    front_fid = front_fid.reshape(N_h, S, R, R)
    front_bary = front_bary.reshape(N_h, S, R, R, 3)

    track_p3d_list = []
    track_mask_list = []
    for h_id in range(N_h):
        for src in range(S):
            # (B, R*R)
            fid = front_fid[h_id][src].reshape(-1)
            bary = front_bary[h_id][src].reshape(-1, 3)
            verts = verts_c[h_id]
            # mask for hit
            mask = fid >= 0
            # torch.set_printoptions(
            #     threshold=float('inf'),   # show all elements
            #     linewidth=2000,           # avoid wrapping
            # )
            # print("fid: ", fid)
            # print("mask: ", mask)

            # (B, R*R, 3) gather vertices
            v0 = verts[:, faces_exp[0, fid, 0], :]   # (B, R*R, 3)
            v1 = verts[:, faces_exp[0, fid, 1], :]
            v2 = verts[:, faces_exp[0, fid, 2], :]

            # barycentric
            p3d = (bary[..., 0:1] * v0 + bary[..., 1:2] * v1 + bary[..., 2:3] * v2)

            # fill non-hit with NaN
            p3d[:, ~mask] = 0.0
            # reshape to (B, R, R, 3)
            p3d = p3d.reshape(S, R, R, 3)
            mask = mask.reshape(R, R)

            # print("mask: ", mask.shape)
            # os.makedirs("output/track_mask", exist_ok=True)
            # ok = cv2.imwrite(f"output/track_mask/track_mask_new_{src}.png", mask.cpu().numpy().astype(np.uint8)*255)
            # print("ok: ", ok)
            
            track_p3d_list.append(p3d)
            track_mask_list.append(mask)
        
    track_p3d_list = torch.stack(track_p3d_list, dim=0)
    track_p3d_list = track_p3d_list.reshape(N_h, S, S, R, R, 3)
    track_mask_list = torch.stack(track_mask_list, dim=0)
    track_mask_list = track_mask_list.reshape(N_h, S, R, R)

    # os.makedirs("output/front_c_debug", exist_ok=True)
    # os.makedirs("output/human_mask_list", exist_ok=True)
    # print("human_mask_list_compact: ", human_mask_list_compact.shape)
    # human_mask_list_compact_new = human_mask_list_compact.reshape(-1, 518, 518)
    # for i in range(front_c.shape[0]):
    #     cv2.imwrite(f"output/front_c_debug/front_c_{i}.png", front_c[i].cpu().numpy().astype(np.uint8))
    #     cv2.imwrite(f"output/human_mask_list/human_mask_list_{i}.png", (human_mask_list_compact_new[i].cpu().numpy().astype(np.uint8))*255)
    front_c = front_c.reshape(N_h, S, R, R, 3)

    # front_c:  torch.Size([40, 518, 518, 3])

    L = 0
    densepose_per_img = []
    track_p3d_per_img = []
    human_mask_per_img = []
    ambiguous_mask_per_img = []
    for batch_id, each in enumerate(human_cnt):
        R = L + each
        densepose_merged = torch.zeros_like(front_c[0])
        track_p3d_merged = torch.zeros_like(track_p3d_list[0])
        human_mask_merged = torch.zeros_like(human_mask_list_compact[0], dtype=bool)
        ambiguous_mask_merged = torch.zeros_like(track_mask_list[0], dtype=bool)
        for i in range(L, R):
            densepose = front_c[i]
            track_p3d = track_p3d_list[i]
            track_mask = track_mask_list[i]
            img_mask = human_mask_list_compact[i].bool()
            valid_mask = track_mask & img_mask
            # densepose:  torch.Size([4, 518, 518, 3])                                                                                                                                                                 
            # track_p3d:  torch.Size([4, 4, 518, 518, 3])                                                                                                                                                              
            # track_mask:  torch.Size([4, 518, 518])                                                                                                                                                                   
            # img_mask:  torch.Size([4, 518, 518])                                                                                                                                                                     
            # valid_mask:  torch.Size([4, 518, 518])
            densepose[~valid_mask] = 0
            track_p3d = track_p3d.permute(0, 2, 3, 4, 1)
            track_p3d[~valid_mask] = 0
            track_p3d = track_p3d.permute(0, 4, 1, 2, 3)

            densepose_merged += densepose
            track_p3d_merged += track_p3d
            human_mask_merged = human_mask_merged | img_mask
            ambiguous_mask_merged = ambiguous_mask_merged | ((~track_mask) & img_mask)
        
        densepose_per_img.append(densepose_merged)
        track_p3d_per_img.append(track_p3d_merged)
        human_mask_per_img.append(human_mask_merged)
        ambiguous_mask_per_img.append(ambiguous_mask_merged)
        
        L += each

    densepose_per_img = torch.stack(densepose_per_img, dim=0)
    track_p3d_per_img = torch.stack(track_p3d_per_img, dim=0)
    human_mask_per_img = torch.stack(human_mask_per_img, dim=0)
    ambiguous_mask_per_img = torch.stack(ambiguous_mask_per_img, dim=0)
    # print("densepose_per_img shape: ", densepose_per_img.shape)
    # print("track_p3d_per_img shape: ", track_p3d_per_img.shape)
    # print("ambiguous_mask_per_img shape: ", ambiguous_mask_per_img.shape)
    # densepose_per_img shape:  torch.Size([10, 4, 518, 518, 3])
    # track_p3d_per_img shape:  torch.Size([10, 4, 4, 518, 518, 3])
    # ambiguous_mask_per_img shape:  torch.Size([10, 4, 518, 518])
    # remove old output folders
    # os.makedirs("output", exist_ok=True)
    # os.makedirs("output/images_output", exist_ok=True)
    # os.makedirs("output/densepose_output", exist_ok=True)
    # # os.makedirs("output/track_p3d_output", exist_ok=True)
    # os.makedirs("output/ambiguous_mask_output", exist_ok=True)
    # for batch_id, each in enumerate(human_cnt):
    #     for i in range(S):
    #         densepose = densepose_per_img[batch_id][i].cpu().numpy().astype(np.uint8)
    #         print("densepose_per_img[batch_id][i]: ", densepose.max(), densepose.min())
    #         cv2.imwrite(
    #             f"output/densepose_output/densepose_{i}.png", densepose
    #         )
    #         # np.save(
    #         #     f"output/track_p3d_output/track_p3d_{i}.npy", track_p3d_per_img[batch_id][i].cpu().numpy()
    #         # )
    #         cv2.imwrite(
    #             f"output/ambiguous_mask_output/ambiguous_mask_{i}.png", (ambiguous_mask_per_img[batch_id][i].cpu().numpy() * 255).astype(np.uint8)
    #         )
    smplx_params_list = [each.to("cpu") for each in smplx_params_list]
    human_mask_list = [each.to("cpu") for each in human_mask_list]
    extrinsics = extrinsics.to("cpu")
    intrinsics = intrinsics.to("cpu")
    densepose_per_img = densepose_per_img.to("cpu")
    track_p3d_per_img = track_p3d_per_img.to("cpu")
    human_mask_per_img = human_mask_per_img.to("cpu")
    ambiguous_mask_per_img = ambiguous_mask_per_img.to("cpu")
    

    return densepose_per_img, track_p3d_per_img, human_mask_per_img, ambiguous_mask_per_img


if __name__ == "__main__":
    npy_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/map-anything/mapanything/datasets/utils/densepose/smplx_densepose.npy"
    data = np.load(npy_path, allow_pickle=True).item()
    vertices = torch.tensor(data["vertices"], dtype=torch.float32).unsqueeze(0)
    faces = torch.tensor(data["faces"], dtype=torch.long).unsqueeze(0)
    colors = data["colors"]

    print("Vertices:", vertices.shape)
    print("Faces:", faces.shape)
    print("Colors:", colors.shape)
    # print("Colors: ", colors)

    # print(faces.min(), faces.max())
    # vertices shape: [B, N, 3, 3], N faces, 3 endpoints, 3 coords
    vertices = vertices[:, faces[0], :]
    colors = torch.tensor(colors[faces[0], :], dtype=torch.float32).unsqueeze(0)
    print("vertices: ", vertices.shape)
    print("colors: ", colors.shape)

    B = 10
    M = faces.shape[1]
    res = 512

    v = vertices.to("cuda")
    vc = colors.to("cuda")

    v = v.expand(B, -1, -1, -1).contiguous()
    vc = vc.expand(B, -1, -1, -1).contiguous()

    front_d, back_d, front_c, back_c = alloc_outputs(B, res, device=v.device)
    ws = alloc_workspace(B, res, Kmax=B * M * 8, device=v.device)

    tile_render.static_render_out(
        v,
        vc,
        res,
        ws["tile_cnt"],
        ws["tile_off"],
        ws["tile_wptr"],
        ws["tile_tris"],
        ws["batch_tot"],
        ws["batch_base"],
        ws["cub_tmp"],
        front_d,
        back_d,
        front_c,
        back_c,
    )
    print("Rendered.")
    print("front_d:", front_d.shape, front_d.dtype)
    print("back_d:", back_d.shape, back_d.dtype)
    print("front_c:", front_c.shape, front_c.dtype)
    print("back_c:", back_c.shape, back_c.dtype)
    front_c = front_c.cpu().numpy()[:, :, :, ::-1]
    back_c = back_c.cpu().numpy()[:, :, :, ::-1]
    # save nF, nB
    # nF_img = (nF[0].cpu().numpy()[:,:,::-1]).astype(np.uint8)
    # nB_img = (nB[0].cpu().numpy()[:,:,::-1]).astype(np.uint8)
    for i in range(B):
        cv2.imwrite(f"nF_{i}.png", front_c[i])
        cv2.imwrite(f"nB_{i}.png", back_c[i])
