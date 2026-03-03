import torch
import trimesh
import open3d as o3d
import numpy as np
import cv2
import os

from densepose.smplx_openpose import SMPLX
from densepose.renderer_pyrd import Renderer
# from densepose.transform_utils import axis_angle_to_rotation_6d_torch, rot6d_to_axis_angle_torch
from densepose.rotation_utils import rotation_6d_to_matrix, axis_angle_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle
# matrix_to_axis_angle

def save_color_pcl(pcl, color, dir, fn):
    # pcl: (n, 3)
    # color: (n, 3)
    os.makedirs(dir, exist_ok=True)
    # save as ply file
    pcl_color = np.hstack([pcl, color])
    ply_header = '''ply
format ascii 1.0
element vertex %d
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
''' % pcl_color.shape[0]
    with open(os.path.join(dir, fn), 'w') as f:
        f.write(ply_header)
        np.savetxt(f, pcl_color, fmt='%f %f %f %d %d %d')

def save_overlay_vis(back, front, dir, fn):
    os.makedirs(dir, exist_ok=True)
    overlay = cv2.addWeighted(back, 0.5, front, 0.5, 0)
    ok = cv2.imwrite(os.path.join(dir, fn), overlay)
    print("imwrite ok =", ok)

def save_vis_rgb(rgb, dir, fn):
    print(rgb.dtype, rgb.min(), rgb.max())
    os.makedirs(dir, exist_ok=True)
    ok = cv2.imwrite(os.path.join(dir, fn), rgb)
    print("imwrite ok =", ok)

def save_vis_mask(mask, dir, fn):
    print(mask.dtype, mask.min(), mask.max())
    os.makedirs(dir, exist_ok=True)
    ok = cv2.imwrite(os.path.join(dir, fn), (mask * 255).astype(np.uint8))
    print("imwrite ok =", ok)

def save_mesh(verts, faces, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mesh = trimesh.Trimesh(vertices=verts.detach().cpu().numpy(), faces=faces.detach().cpu().numpy())
    mesh.export(path)

def create_smplx_model(smplx_model_path):
    smplx_model_male = SMPLX(smplx_model_path, gender='male', ext='npz', num_betas=16, flat_hand_mean=True, use_pca=False)
    smplx_model_female = SMPLX(smplx_model_path, gender='female', ext='npz', num_betas=16, flat_hand_mean=True, use_pca=False)
    smplx_model_neutral = SMPLX(smplx_model_path, gender='neutral', ext='npz', num_betas=16, flat_hand_mean=True, use_pca=False)
    smplx_models = {'model_male': smplx_model_male, 'model_female': smplx_model_female, 'model_neutral': smplx_model_neutral}
    return smplx_models


def get_smplx_vertices(poses, betas, trans, gender, openpose_smplx=True, model_male=None, model_female=None, model_neutral=None):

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

def get_smplx_mesh(smplx_params, gender, smplx_models):
    poses, trans, betas = smplx_params[:, :165], smplx_params[:, 165:168], smplx_params[:, 168:184]
    vertices, joints = get_smplx_vertices(poses, betas, trans, gender, openpose_smplx=True , **smplx_models)
    return vertices, smplx_models["model_male"].faces

def get_smplx_joints(smplx_params, gender, smplx_models):
    poses, trans, betas = smplx_params[:, :165], smplx_params[:, 165:168], smplx_params[:, 168:184]
    vertices, joints = get_smplx_vertices(poses, betas, trans, gender, openpose_smplx=True, **smplx_models)
    return vertices, joints

# def axis_angle_to_matrix(aa):
#     """
#     aa: (B, 3)
#     return: (B, 3, 3)
#     """
#     B = aa.shape[0]
#     angle = torch.linalg.norm(aa, dim=1, keepdim=True).clamp(min=1e-8)
#     axis = aa / angle

#     x, y, z = axis.unbind(dim=1)
#     zero = torch.zeros_like(x)

#     K = torch.stack([
#         zero, -z,    y,
#         z,    zero, -x,
#         -y,   x,    zero
#     ], dim=1).reshape(B, 3, 3)

#     eye = torch.eye(3, device=aa.device).unsqueeze(0)
#     sin = torch.sin(angle).view(B, 1, 1)
#     cos = torch.cos(angle).view(B, 1, 1)

#     R = eye + sin * K + (1 - cos) * (K @ K)
#     return R

# def matrix_to_axis_angle(R):
#     """
#     R: (B, 3, 3)
#     return: (B, 3)
#     """
#     cos = (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2
#     cos = cos.clamp(-1 + 1e-6, 1 - 1e-6)

#     angle = torch.acos(cos)
#     sin = torch.sin(angle)

#     rx = R[:, 2, 1] - R[:, 1, 2]
#     ry = R[:, 0, 2] - R[:, 2, 0]
#     rz = R[:, 1, 0] - R[:, 0, 1]

#     axis = torch.stack([rx, ry, rz], dim=1) / (2 * sin.unsqueeze(1))
#     return axis * angle.unsqueeze(1)


def transform_smplx(smplx_params, cam_ext_i, smplx_models, gender="neutral"):
    pose, transl, beta  = smplx_params[:, :165].float(), smplx_params[:, 165:168].float(), smplx_params[:, 168:184].float()

    cam_rotmat = cam_ext_i[:3, :3].float()
    # new_global_orient = cv2.Rodrigues(np.dot(cam_rotmat, cv2.Rodrigues(pose[:3])[0]))[0].T[0]
    new_global_orient = matrix_to_axis_angle(cam_rotmat.unsqueeze(0) @ axis_angle_to_matrix(pose[:, :3]))
    verts_local, joints_local = get_smplx_vertices(pose, beta, torch.zeros_like(transl).to(pose.device), gender, openpose_smplx=False, **smplx_models)
    j0 = joints_local[:, 0].detach()
    l_translation_ = torch.matmul(cam_rotmat, (transl + j0).T).T
    new_translation = l_translation_ - j0 + cam_ext_i[:3, 3].unsqueeze(0)

    smplx_paramas_new = torch.concat([new_global_orient, pose[:, 3:], new_translation, beta], dim=1)
    return smplx_paramas_new

def transform_smplx_unique_ext(smplx_params, cam_ext, smplx_models, gender="neutral"):
    batch_shape = smplx_params.shape[:-1]
    smplx_params = smplx_params.reshape(-1, smplx_params.shape[-1])
    cam_ext = cam_ext.reshape(-1, 4, 4)
    pose, transl, beta  = smplx_params[:, :165].float(), smplx_params[:, 165:168].float(), smplx_params[:, 168:184].float()

    cam_rotmat = cam_ext[:, :3, :3].float()
    # new_global_orient = cv2.Rodrigues(np.dot(cam_rotmat, cv2.Rodrigues(pose[:3])[0]))[0].T[0]
    new_global_orient = matrix_to_axis_angle(torch.einsum("nij, njk->nik", cam_rotmat, axis_angle_to_matrix(pose[:, :3])))
    verts_local, joints_local = get_smplx_vertices(pose, beta, torch.zeros_like(transl).to(pose.device), gender, openpose_smplx=False, **smplx_models)
    j0 = joints_local[:, 0].detach()
    l_translation_ = torch.einsum("nij, nj->ni", cam_rotmat, (transl + j0))
    new_translation = l_translation_ - j0 + cam_ext[:, :3, 3]

    smplx_paramas_new = torch.concat([new_global_orient, pose[:, 3:], new_translation, beta], dim=1)
    return smplx_paramas_new.reshape(*batch_shape, -1)

def smplx_params_from184_to145(smplx_params):
    B, D = smplx_params.shape
    poses_aa, transl, shape = smplx_params[:, :165].reshape(-1, 55, 3), smplx_params[:, 165:168], smplx_params[:, 168:184]
    poses_aa = poses_aa[:, :22].reshape(-1, 22, 3)
    poses_rotmat = axis_angle_to_matrix(poses_aa)
    poses_rot6d = matrix_to_rotation_6d(poses_rotmat)
    shape = shape[:, :10]
    smplx_params = torch.cat([poses_rot6d.reshape(B, -1), transl.reshape(B, -1), shape.reshape(B, -1)], dim=-1)
    return smplx_params


def smplx_params_from145_to184(smplx_params):
    B, D = smplx_params.shape
    poses_rot6d, transl, shape = smplx_params[:, :132].reshape(-1, 22, 6), smplx_params[:, 132:135], smplx_params[:, 135:145]
    # expand pose from 22 to 55
    poses_rotmat = rotation_6d_to_matrix(poses_rot6d)
    poses_rotmat = torch.cat([poses_rotmat, torch.eye(3, device=smplx_params.device).unsqueeze(0).unsqueeze(0).expand(B, 33, -1, -1)], dim=1)
    poses_aa = matrix_to_axis_angle(poses_rotmat.reshape(-1, 3, 3)).reshape(-1, 55, 3)
    shape = torch.cat([shape[:, :10], torch.zeros(B, 6, device=smplx_params.device)], dim=1)
    smplx_params = torch.cat([poses_aa.reshape(B, -1), transl.reshape(B, -1), shape.reshape(B, -1)], dim=-1)
    return smplx_params

# def visualize_smplx(extrinsic, intrinsic, smplx_params, smplx_models, gender, images, img_save_path="output/smplx_vis"):
#     print("smplx_params: ", smplx_params.shape)
#     for t, (smplx_param_each, gender_each) in enumerate(zip(smplx_params, gender)):
#         for i in range(smplx_param_each.shape[0]):
#             pose, transl, beta = smplx_param_each[i, :165], smplx_param_each[i, 165:168], smplx_param_each[i, 168:184]
#             gender_each = "male" if gender_each == 0 else "female"
#             print("transl: ", transl)
#             verts, _ = get_smplx_vertices(pose, beta, transl, gender_each, openpose_smplx=False, **smplx_models)
#             faces = torch.tensor(smplx_models["model_" + gender_each].faces)

#             # please save as .obj file to local
#             os.makedirs(img_save_path, exist_ok=True)
#             print("intrinsic: ", np.array(intrinsic).shape)
#             print("extrinsic: ", np.array(extrinsic).shape)
#             # print("intrinsic[t][i]: ", intrinsic[t][i])
#             rgb, depth = render_mesh_open3d(verts.detach().numpy(), faces.detach().numpy(), intrinsic[i][0], np.eye(4), (518, 518))
#             # save image 
#             cv2.imwrite(os.path.join(img_save_path, f"smpl_{i}_render.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
#             save_mesh(verts, faces, os.path.join(img_save_path, f"smpl_{i}.obj"))
            
#             # image = (image.squeeze(1).permute(0,2,3,1).cpu().numpy() * DEFAULT_STD + DEFAULT_MEAN).astype(np.float32)
#             # image = np.ascontiguousarray(image)
#             # image = annotate_image(image, kpts.cpu().numpy(), bbx_xys.cpu().numpy())
#             # focal_length = K_fullimg[:, 0, 0, 0]

#             # success = True
#             # for i in range(image.shape[0]):
#             #     vis_img = visualize(image[i], vertices[i], faces, focal_length[i].cpu().numpy())
#             #     success &= cv2.imwrite(os.path.join(save_dir, f"vis_smpl_{i}.png"), vis_img)
#             # print("write success:", success, "dtype:", vis_img.dtype, "shape:", vis_img.shape)
            
#             # with torch.cuda.amp.autocast(enabled=False):
#             #     color = render_color(vertices.float(), faces.int(), R.float(), T.float(), K_fullimg.squeeze(1).float(), image_size=(518, 518))
#             # (40,1,3,518,518) (40,256,256,3)
#             # RGB -> BGR
            
#             # vis_img = 0.5 * image + 0.5 * color
#             # vis_img = np.clip(vis_img[..., ::-1], 0, 255).astype(np.uint8)
#             # print("vis_img: ", vis_img)
def render_mesh_open3d_square(
    verts, faces, color, extrinsic, intrinsic, res,
):

    mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(verts),
        triangles=o3d.utility.Vector3iVector(faces),
    )
    mesh.compute_vertex_normals()

    if color is None:
        mesh.paint_uniform_color([0.1, 0.1, 0.85])
    else:
        mesh.vertex_colors = o3d.utility.Vector3dVector(color)

    # camera intr
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(
        width=res, height=res,
        fx=float(intrinsic[0, 0]),
        fy=float(intrinsic[1, 1]),
        cx=float(intrinsic[0, 2]),
        cy=float(intrinsic[1, 2]),
    )

    renderer = o3d.visualization.rendering.OffscreenRenderer(res, res)
    scene = renderer.scene
    scene.set_background([0, 0, 0, 1])

    # ---- Material with phong-like shading ----
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"              # Phong-style lighting in legacy API
    mat.base_color = [0.2, 0.2, 0.9, 1.0]  # RGBA

    scene.add_geometry("mesh", mesh, mat)

    # ---- enable built-in sun light (only option in this API) ----
    scene.scene.enable_sun_light(True)

    renderer.setup_camera(intr, extrinsic)

    rgb = np.asarray(renderer.render_to_image())
    depth = np.asarray(renderer.render_to_depth_image())
    return rgb, depth

def render_mesh_open3d(
    verts, faces, color, extrinsic, intrinsic, res,
):
    """
    Wrapper that:
      1. Pads camera intrinsics into a square canvas (S x S)
      2. Calls render_mesh_open3d_square
      3. Crops back to (H, W) output
    """
    H, W = res
    S = max(H, W)

    # ---- make copy because intrinsic may be torch or numpy ----
    if hasattr(intrinsic, "clone"):
        K = intrinsic.clone().detach().cpu().numpy()
    else:
        K = intrinsic.copy()

    # ---- shift principal point for square canvas ----
    dx = (S - W) * 0.5
    dy = (S - H) * 0.5
    K[0, 2] += dx
    K[1, 2] += dy

    # ---- call square renderer ----
    rgb_sq, depth_sq = render_mesh_open3d_square(
        verts, faces, color, extrinsic, K, S
    )

    # ---- crop centered square → original ----
    x0 = (S - W) // 2
    y0 = (S - H) // 2
    rgb = rgb_sq[y0:y0+H, x0:x0+W]
    depth = depth_sq[y0:y0+H, x0:x0+W]

    return rgb, depth

def visualize_full(image, verts, faces, focal_length):
    h,w,c = image.shape

    renderer = Renderer(focal_length=focal_length, img_w=w, img_h=h, faces=faces)
    front_view = renderer.render_front_view(verts, bg_img_rgb=image[:, :, ::-1].copy())
    return front_view

def visualize_smplx_overlay(smplx_params, images, intrinsic, smplx_models):
    verts, faces = get_smplx_mesh(smplx_params.unsqueeze(0), "neutral", smplx_models)
    verts_np = verts.squeeze(0).detach().float().cpu().numpy().astype(np.float64)
    color_np = np.ones_like(verts_np)
    smplx_image = render_mesh_open3d(verts_np, faces, color_np, np.eye(4), intrinsic, images.shape[:2])
    # overlay smplx_image on top of original image
    overlay = cv2.addWeighted(images, 0.5, smplx_image, 0.5, 0)
    return overlay

def project_points(points_3d, extrinsics, intrinsics):
    """
    Args:
        points_3d: (..., N, 3)      3D points in world coordinates
        extrinsics: (..., 3, 4)     [R | t] world -> camera
        intrinsics: (..., 3, 3)     camera intrinsics

    Returns:
        points_2d: (..., N, 2)      projected pixel coordinates
    """
    # points_3d:  torch.Size([50, 10475, 3])
    # extrinsics:  torch.Size([10, 5, 3, 4])
    # intrinsics:  torch.Size([10, 5, 3, 3])

    ones = torch.ones_like(points_3d[..., :1])
    points_h = torch.cat([points_3d, ones], dim=-1)  # (..., N, 4)

    cam_points = torch.einsum('...ij,...nj->...ni', extrinsics, points_h)
    pixels_h = torch.einsum('...ij,...nj->...ni', intrinsics, cam_points)

    return pixels_h[..., :2] / pixels_h[..., 2:3]
