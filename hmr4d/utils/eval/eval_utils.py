import torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path


@torch.no_grad()
def compute_camcoord_metrics(batch, pelvis_idxs=[1, 2], fps=30, mask=None):
    """
    Args:
        batch (dict): {
            "pred_j3d": (..., J, 3) tensor
            "target_j3d":
            "pred_verts":
            "target_verts":
        }
    Returns:
        cam_coord_metrics (dict): {
            "pa_mpjpe": (..., ) numpy array
            "mpjpe":
            "pve":
            "accel":
        }
    """
    # All data is in camera coordinates
    pred_j3d = batch["pred_j3d"].cpu()  # (..., J, 3)
    target_j3d = batch["target_j3d"].cpu()
    pred_verts = batch["pred_verts"].cpu()
    target_verts = batch["target_verts"].cpu()

    if mask is not None:
        mask = mask.cpu()
        pred_j3d = pred_j3d[mask].clone()
        target_j3d = target_j3d[mask].clone()
        pred_verts = pred_verts[mask].clone()
        target_verts = target_verts[mask].clone()
    assert "mask" not in batch

    # Align by pelvis
    pred_j3d, target_j3d, pred_verts, target_verts = batch_align_by_pelvis(
        [pred_j3d, target_j3d, pred_verts, target_verts], pelvis_idxs=pelvis_idxs
    )

    # Metrics
    m2mm = 1000
    S1_hat = batch_compute_similarity_transform_torch(pred_j3d, target_j3d)
    pa_mpjpe = compute_jpe(S1_hat, target_j3d) * m2mm
    mpjpe = compute_jpe(pred_j3d, target_j3d) * m2mm
    pve = compute_jpe(pred_verts, target_verts) * m2mm
    accel = compute_error_accel(joints_pred=pred_j3d, joints_gt=target_j3d, fps=fps)

    camcoord_metrics = {
        "pa_mpjpe": pa_mpjpe,
        "mpjpe": mpjpe,
        "pve": pve,
        "accel": accel,
    }
    return camcoord_metrics


def chamfer_distance(p1, p2):
    """
    p1: (N, 3)
    p2: (M, 3)
    """
    if p1.shape[0] == 0 or p2.shape[0] == 0:
        return torch.tensor(0.0, device=p1.device)
    dist = torch.cdist(p1, p2)  # (N, M)
    cd = dist.min(dim=0)[0].mean()
    # dist.min(dim=1)[0].mean() + 
    return cd


def _flatten_valid_camera_points(
    points,
    depth_percentile_range=(2.0, 98.0),
    min_points_for_percentile=20,
):
    """Convert camera-frame points to shape (N, 3), filter invalid rows, and remove depth outliers."""
    pts = torch.as_tensor(points, dtype=torch.float32)
    if pts.numel() == 0:
        return torch.empty((0, 3), dtype=torch.float32)

    if pts.ndim == 3 and pts.shape[-1] == 3:
        pts = pts.reshape(-1, 3)
    elif pts.ndim != 2 or pts.shape[-1] != 3:
        raise ValueError(f"Expected (..., 3) points, got shape: {tuple(pts.shape)}")

    valid = torch.isfinite(pts).all(dim=-1)
    non_zero = pts.abs().sum(dim=-1) > 0
    in_front = pts[:, 2] > 0
    pts = pts[valid & non_zero & in_front]

    if pts.shape[0] < min_points_for_percentile:
        return pts

    if depth_percentile_range is None:
        return pts

    low_p, high_p = depth_percentile_range
    if not (0.0 <= low_p < high_p <= 100.0):
        raise ValueError(
            f"depth_percentile_range must satisfy 0 <= low < high <= 100, got {depth_percentile_range}"
        )

    depth = pts[:, 2]
    depth_low = torch.quantile(depth, low_p / 100.0)
    depth_high = torch.quantile(depth, high_p / 100.0)
    keep = (depth >= depth_low) & (depth <= depth_high)
    return pts[keep]


@torch.no_grad()
def render_visible_vertices_in_camera_frame(
    vertices,
    faces=None,
    azimuth_bins=720,
    elevation_bins=360,
    eps=1e-8,
    return_maps=False,
):
    """
    Render visible vertices from camera origin (camera frame) using spherical z-buffering.

    Args:
        vertices: (V, 3) camera-frame vertices.
        faces: optional (F, 3), only used to expand visibility to adjacent triangle vertices.
        azimuth_bins: number of horizontal bins.
        elevation_bins: number of vertical bins.
        eps: numerical stability epsilon.
        return_maps: if True, also return depth/index maps in spherical camera frame.

    Returns:
        dict with:
            "visible_vertices": (Nv, 3)
            "visible_mask": (V,) bool
            "visible_indices": (Nv,)
            optional "depth_map": (elevation_bins, azimuth_bins)
            optional "vertex_index_map": (elevation_bins, azimuth_bins)
    """
    verts = torch.as_tensor(vertices, dtype=torch.float32)
    if verts.ndim != 2 or verts.shape[-1] != 3:
        raise ValueError(f"Expected vertices shape (V, 3), got {tuple(verts.shape)}")

    finite = torch.isfinite(verts).all(dim=-1)
    in_front = verts[:, 2] > 0
    valid_mask = finite & in_front

    visible_mask = torch.zeros(verts.shape[0], dtype=torch.bool)
    if valid_mask.sum() == 0:
        ret = {
            "visible_vertices": verts[visible_mask],
            "visible_mask": visible_mask,
            "visible_indices": torch.where(visible_mask)[0],
        }
        if return_maps:
            ret["depth_map"] = torch.full((elevation_bins, azimuth_bins), torch.inf, dtype=torch.float32)
            ret["vertex_index_map"] = torch.full((elevation_bins, azimuth_bins), -1, dtype=torch.long)
        return ret

    valid_indices = torch.where(valid_mask)[0]
    valid_verts = verts[valid_mask]

    depth = valid_verts.norm(dim=-1)
    dirs = valid_verts / (depth[:, None] + eps)

    az = torch.atan2(dirs[:, 0], dirs[:, 2])
    el = torch.atan2(dirs[:, 1], torch.sqrt(dirs[:, 0] ** 2 + dirs[:, 2] ** 2) + eps)

    az_bin = ((az + np.pi) / (2.0 * np.pi) * azimuth_bins).floor().long().clamp(0, azimuth_bins - 1)
    el_bin = ((el + np.pi / 2.0) / np.pi * elevation_bins).floor().long().clamp(0, elevation_bins - 1)
    key = az_bin * elevation_bins + el_bin

    order = torch.argsort(depth, descending=False)
    key_sorted = key[order]
    is_first = torch.ones_like(key_sorted, dtype=torch.bool)
    is_first[1:] = key_sorted[1:] != key_sorted[:-1]
    keep = order[is_first]

    visible_indices = valid_indices[keep]
    visible_mask[visible_indices] = True

    if faces is not None:
        faces_tensor = torch.as_tensor(faces, dtype=torch.long)
        face_hit = visible_mask[faces_tensor].any(dim=-1)
        if face_hit.any():
            expanded = torch.unique(faces_tensor[face_hit].reshape(-1))
            visible_mask[expanded] = True

    ret = {
        "visible_vertices": verts[visible_mask],
        "visible_mask": visible_mask,
        "visible_indices": torch.where(visible_mask)[0],
    }

    if return_maps:
        depth_map = torch.full((elevation_bins, azimuth_bins), torch.inf, dtype=torch.float32)
        vertex_index_map = torch.full((elevation_bins, azimuth_bins), -1, dtype=torch.long)
        depth_map[el_bin[keep], az_bin[keep]] = depth[keep]
        vertex_index_map[el_bin[keep], az_bin[keep]] = valid_indices[keep]
        ret["depth_map"] = depth_map
        ret["vertex_index_map"] = vertex_index_map

    return ret


def _project_and_filter_vertices_with_human_mask(vertices, intrinsics, human_mask):
    """Keep only vertices whose projected pixels fall inside a human mask."""
    verts = torch.as_tensor(vertices, dtype=torch.float32)
    if verts.numel() == 0:
        return verts

    if intrinsics is None or human_mask is None:
        return verts

    K = torch.as_tensor(intrinsics, dtype=torch.float32)
    if K.shape != (3, 3):
        return verts

    mask_2d = torch.as_tensor(human_mask)
    if mask_2d.ndim > 2:
        mask_2d = mask_2d.squeeze()
    if mask_2d.ndim != 2:
        return verts
    mask_2d = mask_2d.bool()

    z = verts[:, 2]
    valid_z = torch.isfinite(z) & (z > 0)
    if valid_z.sum() == 0:
        return verts[:0]

    x = verts[:, 0]
    y = verts[:, 1]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = fx * (x / z) + cx
    v = fy * (y / z) + cy

    u_idx = torch.round(u).long()
    v_idx = torch.round(v).long()

    H, W = mask_2d.shape
    in_bounds = (u_idx >= 0) & (u_idx < W) & (v_idx >= 0) & (v_idx < H)
    valid = valid_z & torch.isfinite(u) & torch.isfinite(v) & in_bounds
    if valid.sum() == 0:
        return verts[:0]

    keep_mask = torch.zeros_like(valid)
    valid_idx = torch.where(valid)[0]
    keep_mask[valid_idx] = mask_2d[v_idx[valid_idx], u_idx[valid_idx]]
    return verts[keep_mask]


def _prepare_per_frame_items(data, num_frames, frame_mask=None, name="data"):
    """Normalize input containers to per-frame list with optional frame filtering."""
    if data is None:
        return [None] * num_frames

    if torch.is_tensor(data):
        if frame_mask is not None:
            frame_mask = frame_mask.bool()
            if data.ndim >= 1 and data.shape[0] == frame_mask.shape[0]:
                data = data[frame_mask]
            elif data.ndim >= 2 and data.shape[1] == frame_mask.shape[0]:
                data = data[:, frame_mask]

        if data.ndim == 2 and data.shape == (3, 3):
            return [data] * num_frames
        if data.ndim >= 3 and data.shape[-2:] == (3, 3):
            if data.ndim == 4 and data.shape[0] == 1:
                data = data[0]
            if data.shape[0] == num_frames:
                return [data[i] for i in range(num_frames)]
            raise ValueError(f"Mismatched frame count for {name}: expected {num_frames}, got {data.shape[0]}")

        if data.ndim == 2:
            if data.shape[0] == num_frames:
                return [data[i] for i in range(num_frames)]
            raise ValueError(f"Mismatched frame count for {name}: expected {num_frames}, got {data.shape[0]}")

        if data.ndim == 3:
            if data.shape[0] == num_frames:
                return [data[i] for i in range(num_frames)]
            if data.shape[0] == 1:
                return [data[0]] * num_frames
            raise ValueError(f"Mismatched frame count for {name}: expected {num_frames}, got {data.shape[0]}")

        if data.ndim == 4:
            if data.shape[0] == num_frames:
                return [data[i] for i in range(num_frames)]
            if data.shape[1] == num_frames:
                data = data[0]
                return [data[i] for i in range(num_frames)]
            raise ValueError(f"Mismatched frame count for {name}: expected {num_frames}, got {data.shape[:2]}")

        raise ValueError(f"Unsupported tensor shape for {name}: {tuple(data.shape)}")

    items = list(data)
    if frame_mask is not None:
        items = [x for x, m in zip(items, frame_mask.tolist()) if m]

    if len(items) == 1 and num_frames > 1:
        return items * num_frames
    if len(items) != num_frames:
        raise ValueError(f"Mismatched frame count for {name}: expected {num_frames}, got {len(items)}")
    return items


def _depth_map_to_camera_point_map(depth_map, intrinsics):
    """Unproject a depth map into camera-frame 3D points."""
    depth = torch.as_tensor(depth_map, dtype=torch.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected depth map shape (H, W), got {tuple(depth.shape)}")

    K = torch.as_tensor(intrinsics, dtype=torch.float32, device=depth.device)
    if K.shape != (3, 3):
        raise ValueError(f"Expected intrinsics shape (3, 3), got {tuple(K.shape)}")

    H, W = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=torch.float32),
        torch.arange(W, device=depth.device, dtype=torch.float32),
        indexing="ij",
    )

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    x = (xs - cx) * depth / fx
    y = (ys - cy) * depth / fy
    point_map = torch.stack([x, y, depth], dim=-1)
    valid_mask = torch.isfinite(point_map).all(dim=-1) & (depth > 0)
    return point_map, valid_mask


def _render_visible_point_map_in_camera_frame(vertices, faces, intrinsics, human_mask=None):
    """Render the SMPL mesh to a depth map, unproject it, and keep visible human pixels."""
    if intrinsics is None:
        return torch.empty((0, 3), dtype=torch.float32)

    from unish.utils.renderer import Renderer

    render_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verts = torch.as_tensor(vertices, dtype=torch.float32, device=render_device)
    K = torch.as_tensor(intrinsics, dtype=torch.float32, device=render_device)

    width = max(int(round(float(K[0, 2]) * 2.0)), 1)
    height = max(int(round(float(K[1, 2]) * 2.0)), 1)

    renderer = Renderer(width, height, device=render_device, faces=faces, K=K)
    renderer.create_camera(R=torch.eye(3, device=render_device), T=torch.zeros(3, device=render_device))

    depth_map, render_mask = renderer.render_depth_only(verts)
    point_map, valid_depth_mask = _depth_map_to_camera_point_map(depth_map, K)

    keep_mask = render_mask.bool() & valid_depth_mask

    if keep_mask.sum() == 0:
        return torch.empty((0, 3), dtype=torch.float32)

    return point_map[keep_mask]


def _save_points_to_ply(points, file_path):
    """Save points with shape (N, 3) to an ASCII PLY file."""
    pts = torch.as_tensor(points, dtype=torch.float32).detach().cpu()
    if pts.numel() == 0:
        pts = torch.empty((0, 3), dtype=torch.float32)
    elif pts.ndim != 2 or pts.shape[-1] != 3:
        pts = pts.reshape(-1, 3)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for p in pts:
            f.write(f"{float(p[0]):.8f} {float(p[1]):.8f} {float(p[2]):.8f}\n")

@torch.no_grad()
def compute_camcoord_human_scene_synchronize_metrics(
    batch,
    faces,
    valid_human_points_cam_list,
    pred_intrinsics=None,
    human_mask_list=None,
    mask=None,
    azimuth_bins=720,
    elevation_bins=360,
    depth_percentile_range=[(0.0, 100.0), (5.0, 95.0), (10.0, 90.0)],
    min_points_for_percentile=20,
):
    """
    Compute frame-wise chamfer distance between visible predicted vertices and valid human camera-frame points.

    Args:
        batch: contains "pred_verts" in camera coordinates with shape (N, V, 3)
        faces: mesh faces (F, 3)
        valid_human_points_cam_list: list/array/tensor with per-frame points (..., 3)
        pred_intrinsics: optional predicted intrinsics per frame (..., 3, 3)
        human_mask_list: optional human mask per frame (..., H, W), used to filter projected visible vertices
        mask: optional frame-validity mask
        depth_percentile_range: (low, high) percentile range on depth (z) to reject outlier points
        min_points_for_percentile: minimum number of points to enable percentile filtering
    Returns:
        dict[str, np.ndarray]:
            - "chamfer_abs": frame-wise absolute chamfer distance (meters)
            - "chamfer_norm_pct": frame-wise normalized chamfer percentage
            - "xy_scale_mse": frame-wise XY variance L1 error from the rendered point map (legacy key name)
            - "chamfer": alias of "chamfer_abs" for backward compatibility
            - additional per-threshold keys with suffix "_p{low}_{high}", e.g.:
                "chamfer_abs_p0_100", "xy_scale_mse_p5_95"
    """
    def _format_pct_suffix(low_p, high_p):
        def _fmt(v):
            if float(v).is_integer():
                return str(int(v))
            return str(v).replace(".", "p")

        return f"p{_fmt(low_p)}_{_fmt(high_p)}"

    # Allow both a single percentile range tuple (low, high) and multiple ranges
    if depth_percentile_range is None:
        depth_percentile_ranges = [None]
    elif isinstance(depth_percentile_range, (list, tuple)):
        if (
            len(depth_percentile_range) == 2
            and all(isinstance(x, (int, float)) for x in depth_percentile_range)
        ):
            depth_percentile_ranges = [tuple(float(x) for x in depth_percentile_range)]
        else:
            depth_percentile_ranges = []
            for r in depth_percentile_range:
                if r is None:
                    depth_percentile_ranges.append(None)
                elif isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r):
                    depth_percentile_ranges.append((float(r[0]), float(r[1])))
                else:
                    raise ValueError(
                        "depth_percentile_range must be (low, high) or a list of (low, high), "
                        f"got invalid element: {r}"
                    )
            if len(depth_percentile_ranges) == 0:
                raise ValueError("depth_percentile_range list is empty")
    else:
        raise ValueError(
            "depth_percentile_range must be None, (low, high), or a list of (low, high), "
            f"got {type(depth_percentile_range)}"
        )

    verts = batch["pred_verts"].cpu()  # (N, V, 3)
    frame_mask = None
    if mask is not None:
        frame_mask = mask.cpu().bool()
        verts = verts[frame_mask].clone()

    num_frames = verts.shape[0]
    points_per_frame = _prepare_per_frame_items(valid_human_points_cam_list, num_frames=num_frames, frame_mask=frame_mask, name="valid_human_points_cam_list")
    intrinsics_per_frame = _prepare_per_frame_items(pred_intrinsics, num_frames=num_frames, frame_mask=frame_mask, name="pred_intrinsics")
    human_masks_per_frame = _prepare_per_frame_items(human_mask_list, num_frames=num_frames, frame_mask=frame_mask, name="human_mask_list")

    frame_metrics_by_range = {}
    suffixes = []
    for r in depth_percentile_ranges:
        if r is None:
            suffix = "pnone"
        else:
            suffix = _format_pct_suffix(r[0], r[1])
        suffixes.append(suffix)
        frame_metrics_by_range[suffix] = {
            "chamfer_abs": [],
            "chamfer_norm_pct": [],
            "xy_scale_mse": [],
        }

    debug_dir = Path("./debug_ply")
    debug_dir.mkdir(exist_ok=True)
    for i in range(verts.shape[0]):
        point_map_verts = _render_visible_point_map_in_camera_frame(verts[i], faces=faces, intrinsics=intrinsics_per_frame[i], human_mask=None)

        # point_map_ply_path = debug_dir / f"frame_{i:06d}_point_map_verts.ply"
        # _save_points_to_ply(point_map_verts, point_map_ply_path)

        for r, suffix in zip(depth_percentile_ranges, suffixes):
            target_points = _flatten_valid_camera_points(points_per_frame[i], depth_percentile_range=r, min_points_for_percentile=min_points_for_percentile)
            # target_points_ply_path = debug_dir / f"frame_{i:06d}_target_points_{suffix}.ply"
            # _save_points_to_ply(target_points, target_points_ply_path)
            if point_map_verts.shape[0] == 0 or target_points.shape[0] == 0:
                zero = torch.tensor(0.0, dtype=torch.float32)
                frame_metrics_by_range[suffix]["chamfer_abs"].append(zero)
                frame_metrics_by_range[suffix]["chamfer_norm_pct"].append(zero)
                frame_metrics_by_range[suffix]["xy_scale_mse"].append(zero)
                continue

            target_points_for_metric = target_points.to(point_map_verts.device)

            cd_abs = chamfer_distance(point_map_verts, target_points_for_metric)
            mean_depth = target_points_for_metric[:, 2].mean()
            if torch.isfinite(mean_depth) and mean_depth > 1e-8:
                cd_norm_pct = (cd_abs / mean_depth) * 100.0
            else:
                cd_norm_pct = torch.tensor(0.0, dtype=torch.float32)

            point_map_xy_var = point_map_verts[:, :2].var(dim=0, unbiased=False)
            target_xy_var = target_points_for_metric[:, :2].var(dim=0, unbiased=False)
            xy_scale_mse = (point_map_xy_var - target_xy_var).abs().mean()

            frame_metrics_by_range[suffix]["chamfer_abs"].append(cd_abs.detach().cpu().float())
            frame_metrics_by_range[suffix]["chamfer_norm_pct"].append(cd_norm_pct.detach().cpu().float())
            frame_metrics_by_range[suffix]["xy_scale_mse"].append(xy_scale_mse.detach().cpu().float())

    # Build return dict with both backward-compatible keys and per-threshold keys
    ret = {}
    for suffix in suffixes:
        chamfer_abs = torch.stack(frame_metrics_by_range[suffix]["chamfer_abs"], dim=0).cpu().numpy()
        chamfer_norm_pct = torch.stack(frame_metrics_by_range[suffix]["chamfer_norm_pct"], dim=0).cpu().numpy()
        xy_scale_mse = torch.stack(frame_metrics_by_range[suffix]["xy_scale_mse"], dim=0).cpu().numpy()

        ret[f"chamfer_abs_{suffix}"] = chamfer_abs
        ret[f"chamfer_norm_pct_{suffix}"] = chamfer_norm_pct
        ret[f"xy_scale_mse_{suffix}"] = xy_scale_mse

    return ret


@torch.no_grad()
def compute_global_metrics(batch, mask=None):
    """Follow WHAM, the input has skipped invalid frames
    Args:
        batch (dict): {
            "pred_j3d_glob": (F, J, 3) tensor
            "target_j3d_glob":
            "pred_verts_glob":
            "target_verts_glob":
        }
    Returns:
        global_metrics (dict): {
            "wa2_mpjpe": (F, ) numpy array
            "waa_mpjpe":
            "rte":
            "jitter":
            "fs":
        }
    """
    # All data is in global coordinates
    pred_j3d_glob = batch["pred_j3d_glob"].cpu()  # (..., J, 3)
    target_j3d_glob = batch["target_j3d_glob"].cpu()
    pred_verts_glob = batch["pred_verts_glob"].cpu()
    target_verts_glob = batch["target_verts_glob"].cpu()
    if mask is not None:
        mask = mask.cpu()
        pred_j3d_glob = pred_j3d_glob[mask].clone()
        target_j3d_glob = target_j3d_glob[mask].clone()
        pred_verts_glob = pred_verts_glob[mask].clone()
        target_verts_glob = target_verts_glob[mask].clone()
    assert "mask" not in batch

    seq_length = pred_j3d_glob.shape[0]

    # Use chunk to compare
    chunk_length = 100
    wa2_mpjpe, waa_mpjpe = [], []
    for start in range(0, seq_length, chunk_length):
        end = min(seq_length, start + chunk_length)

        target_j3d = target_j3d_glob[start:end].clone().cpu()
        pred_j3d = pred_j3d_glob[start:end].clone().cpu()

        w_j3d = first_align_joints(target_j3d, pred_j3d)
        wa_j3d = global_align_joints(target_j3d, pred_j3d)

        if False:
            from hmr4d.utils.wis3d_utils import make_wis3d, add_motion_as_lines

            wis3d = make_wis3d(name="debug-metric_utils")
            add_motion_as_lines(target_j3d, wis3d, name="target_j3d")
            add_motion_as_lines(pred_j3d, wis3d, name="pred_j3d")
            add_motion_as_lines(w_j3d, wis3d, name="pred_w2_j3d")
            add_motion_as_lines(wa_j3d, wis3d, name="pred_wa_j3d")

        wa2_mpjpe.append(compute_jpe(target_j3d, w_j3d))
        waa_mpjpe.append(compute_jpe(target_j3d, wa_j3d))

    # Metrics
    m2mm = 1000
    wa2_mpjpe = np.concatenate(wa2_mpjpe) * m2mm
    waa_mpjpe = np.concatenate(waa_mpjpe) * m2mm

    # Additional Metrics
    rte = compute_rte(target_j3d_glob[:, 0].cpu(), pred_j3d_glob[:, 0].cpu()) * 1e2
    jitter = compute_jitter(pred_j3d_glob, fps=30)
    foot_sliding = compute_foot_sliding(target_verts_glob, pred_verts_glob) * m2mm

    global_metrics = {
        "wa2_mpjpe": wa2_mpjpe,
        "waa_mpjpe": waa_mpjpe,
        "rte": rte,
        "jitter": jitter,
        "fs": foot_sliding,
    }
    return global_metrics


@torch.no_grad()
def compute_camcoord_perjoint_metrics(batch, pelvis_idxs=[1, 2]):
    """
    Args:
        batch (dict): {
            "pred_j3d": (..., J, 3) tensor
            "target_j3d":
        }
    Returns:
        cam_coord_metrics (dict): {
            "pa_mpjpe": (..., ) numpy array
            "mpjpe":
            "pve":
            "accel":
        }
    """
    # All data is in camera coordinates
    pred_j3d = batch["pred_j3d"].cpu()  # (..., J, 3)
    target_j3d = batch["target_j3d"].cpu()
    pred_verts = batch["pred_verts"].cpu()
    target_verts = batch["target_verts"].cpu()

    # Align by pelvis
    pred_j3d, target_j3d, pred_verts, target_verts = batch_align_by_pelvis(
        [pred_j3d, target_j3d, pred_verts, target_verts], pelvis_idxs=pelvis_idxs
    )
    # Metrics
    m2mm = 1000
    perjoint_mpjpe = compute_perjoint_jpe(pred_j3d, target_j3d) * m2mm

    camcoord_perjoint_metrics = {
        "mpjpe": perjoint_mpjpe,
    }
    return camcoord_perjoint_metrics


# ===== Utilities =====


def compute_jpe(S1, S2):
    return torch.sqrt(((S1 - S2) ** 2).sum(dim=-1)).mean(dim=-1).numpy()


def compute_perjoint_jpe(S1, S2):
    return torch.sqrt(((S1 - S2) ** 2).sum(dim=-1)).numpy()


def batch_align_by_pelvis(data_list, pelvis_idxs=[1, 2]):
    """
    Assumes data is given as [pred_j3d, target_j3d, pred_verts, target_verts].
    Each data is in shape of (frames, num_points, 3)
    Pelvis is notated as one / two joints indices.
    Align all data to the corresponding pelvis location.
    """

    pred_j3d, target_j3d, pred_verts, target_verts = data_list

    pred_pelvis = pred_j3d[:, pelvis_idxs].mean(dim=1, keepdims=True).clone()
    target_pelvis = target_j3d[:, pelvis_idxs].mean(dim=1, keepdims=True).clone()

    # Align to the pelvis
    pred_j3d = pred_j3d - pred_pelvis
    target_j3d = target_j3d - target_pelvis
    pred_verts = pred_verts - pred_pelvis
    target_verts = target_verts - target_pelvis

    return (pred_j3d, target_j3d, pred_verts, target_verts)


def batch_compute_similarity_transform_torch(S1, S2):
    """
    Computes a similarity transform (sR, t) that takes
    a set of 3D points S1 (3 x N) closest to a set of 3D points S2,
    where R is an 3x3 rotation matrix, t 3x1 translation, s scale.
    i.e. solves the orthogonal Procrutes problem.
    """
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1 = S1.permute(0, 2, 1)
        S2 = S2.permute(0, 2, 1)
        transposed = True
    assert S2.shape[1] == S1.shape[1]

    # 1. Remove mean.
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)

    X1 = S1 - mu1
    X2 = S2 - mu2

    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1**2, dim=1).sum(dim=1)

    # 3. The outer product of X1 and X2.
    K = X1.bmm(X2.permute(0, 2, 1))

    # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
    # singular vectors of K.
    U, s, V = torch.svd(K)

    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0], 1, 1)
    Z[:, -1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0, 2, 1))))

    # Construct R.
    R = V.bmm(Z.bmm(U.permute(0, 2, 1)))

    # 5. Recover scale.
    scale = torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / var1

    # 6. Recover translation.
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))

    # 7. Error:
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t

    if transposed:
        S1_hat = S1_hat.permute(0, 2, 1)

    return S1_hat


def compute_error_accel(joints_gt, joints_pred, valid_mask=None, fps=None):
    """
    Use [i-1, i, i+1] to compute acc at frame_i. The acceleration error:
        1/(n-2) \sum_{i=1}^{n-1} X_{i-1} - 2X_i + X_{i+1}
    Note that for each frame that is not visible, three entries(-1, 0, +1) in the
    acceleration error will be zero'd out.
    Args:
        joints_gt : (F, J, 3)
        joints_pred : (F, J, 3)
        valid_mask : (F)
    Returns:
        error_accel (F-2) when valid_mask is None, else (F'), F' <= F-2
    """
    # (F, J, 3) -> (F-2) per-joint
    accel_gt = joints_gt[:-2] - 2 * joints_gt[1:-1] + joints_gt[2:]
    accel_pred = joints_pred[:-2] - 2 * joints_pred[1:-1] + joints_pred[2:]
    normed = np.linalg.norm(accel_pred - accel_gt, axis=-1).mean(axis=-1)
    if fps is not None:
        normed = normed * fps**2

    if valid_mask is None:
        new_vis = np.ones(len(normed), dtype=bool)
    else:
        invis = np.logical_not(valid_mask)
        invis1 = np.roll(invis, -1)
        invis2 = np.roll(invis, -2)
        new_invis = np.logical_or(invis, np.logical_or(invis1, invis2))[:-2]
        new_vis = np.logical_not(new_invis)
        if new_vis.sum() == 0:
            print("Warning!!! no valid acceleration error to compute.")

    return normed[new_vis]


def compute_rte(target_trans, pred_trans):
    # Compute the global alignment
    _, rot, trans = align_pcl(target_trans[None, :], pred_trans[None, :], fixed_scale=True)
    pred_trans_hat = (torch.einsum("tij,tnj->tni", rot, pred_trans[None, :]) + trans[None, :])[0]

    # Compute the entire displacement of ground truth trajectory
    disps, disp = [], 0
    for p1, p2 in zip(target_trans, target_trans[1:]):
        delta = (p2 - p1).norm(2, dim=-1)
        disp += delta
        disps.append(disp)

    # Compute absolute root-translation-error (RTE)
    rte = torch.norm(target_trans - pred_trans_hat, 2, dim=-1)

    # Normalize it to the displacement
    return (rte / disp).numpy()


def compute_jitter(joints, fps=30):
    """compute jitter of the motion
    Args:
        joints (N, J, 3).
        fps (float).
    Returns:
        jitter (N-3).
    """
    pred_jitter = torch.norm(
        (joints[3:] - 3 * joints[2:-1] + 3 * joints[1:-2] - joints[:-3]) * (fps**3),
        dim=2,
    ).mean(dim=-1)

    return pred_jitter.cpu().numpy() / 10.0


def compute_foot_sliding(target_verts, pred_verts, thr=1e-2):
    """compute foot sliding error
    The foot ground contact label is computed by the threshold of 1 cm/frame
    Args:
        target_verts (N, 6890, 3).
        pred_verts (N, 6890, 3).
    Returns:
        error (N frames in contact).
    """
    assert target_verts.shape == pred_verts.shape
    assert target_verts.shape[-2] == 6890

    # Foot vertices idxs
    foot_idxs = [3216, 3387, 6617, 6787]

    # Compute contact label
    foot_loc = target_verts[:, foot_idxs]
    foot_disp = (foot_loc[1:] - foot_loc[:-1]).norm(2, dim=-1)
    contact = foot_disp[:] < thr

    pred_feet_loc = pred_verts[:, foot_idxs]
    pred_disp = (pred_feet_loc[1:] - pred_feet_loc[:-1]).norm(2, dim=-1)

    error = pred_disp[contact]

    return error.cpu().numpy()


def convert_joints22_to_24(joints22, ratio2220=0.3438, ratio2321=0.3345):
    joints24 = torch.zeros(*joints22.shape[:-2], 24, 3).to(joints22.device)
    joints24[..., :22, :] = joints22
    joints24[..., 22, :] = joints22[..., 20, :] + ratio2220 * (joints22[..., 20, :] - joints22[..., 18, :])
    joints24[..., 23, :] = joints22[..., 21, :] + ratio2321 * (joints22[..., 21, :] - joints22[..., 19, :])
    return joints24


def align_pcl(Y, X, weight=None, fixed_scale=False):
    """align similarity transform to align X with Y using umeyama method
    X' = s * R * X + t is aligned with Y
    :param Y (*, N, 3) first trajectory
    :param X (*, N, 3) second trajectory
    :param weight (*, N, 1) optional weight of valid correspondences
    :returns s (*, 1), R (*, 3, 3), t (*, 3)
    """
    *dims, N, _ = Y.shape
    N = torch.ones(*dims, 1, 1) * N

    if weight is not None:
        Y = Y * weight
        X = X * weight
        N = weight.sum(dim=-2, keepdim=True)  # (*, 1, 1)

    # subtract mean
    my = Y.sum(dim=-2) / N[..., 0]  # (*, 3)
    mx = X.sum(dim=-2) / N[..., 0]
    y0 = Y - my[..., None, :]  # (*, N, 3)
    x0 = X - mx[..., None, :]

    if weight is not None:
        y0 = y0 * weight
        x0 = x0 * weight

    # correlation
    C = torch.matmul(y0.transpose(-1, -2), x0) / N  # (*, 3, 3)
    U, D, Vh = torch.linalg.svd(C)  # (*, 3, 3), (*, 3), (*, 3, 3)

    S = torch.eye(3).reshape(*(1,) * (len(dims)), 3, 3).repeat(*dims, 1, 1)
    neg = torch.det(U) * torch.det(Vh.transpose(-1, -2)) < 0
    S[neg, 2, 2] = -1

    R = torch.matmul(U, torch.matmul(S, Vh))  # (*, 3, 3)

    D = torch.diag_embed(D)  # (*, 3, 3)
    if fixed_scale:
        s = torch.ones(*dims, 1, device=Y.device, dtype=torch.float32)
    else:
        var = torch.sum(torch.square(x0), dim=(-1, -2), keepdim=True) / N  # (*, 1, 1)
        s = torch.diagonal(torch.matmul(D, S), dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) / var[..., 0]  # (*, 1)

    t = my - s * torch.matmul(R, mx[..., None])[..., 0]  # (*, 3)

    return s, R, t


def global_align_joints(gt_joints, pred_joints):
    """
    :param gt_joints (T, J, 3)
    :param pred_joints (T, J, 3)
    """
    s_glob, R_glob, t_glob = align_pcl(gt_joints.reshape(-1, 3), pred_joints.reshape(-1, 3))
    pred_glob = s_glob * torch.einsum("ij,tnj->tni", R_glob, pred_joints) + t_glob[None, None]
    return pred_glob


def first_align_joints(gt_joints, pred_joints):
    """
    align the first two frames
    :param gt_joints (T, J, 3)
    :param pred_joints (T, J, 3)
    """
    # (1, 1), (1, 3, 3), (1, 3)
    s_first, R_first, t_first = align_pcl(gt_joints[:2].reshape(1, -1, 3), pred_joints[:2].reshape(1, -1, 3))
    pred_first = s_first * torch.einsum("tij,tnj->tni", R_first, pred_joints) + t_first[:, None]
    return pred_first


def rearrange_by_mask(x, mask):
    """
    x (L, *)
    mask (M,), M >= L
    """
    M = mask.size(0)
    L = x.size(0)
    if M == L:
        return x
    assert M > L
    assert mask.sum() == L
    x_rearranged = torch.zeros((M, *x.size()[1:]), dtype=x.dtype, device=x.device)
    x_rearranged[mask] = x
    return x_rearranged


def as_np_array(d):
    if isinstance(d, torch.Tensor):
        return d.cpu().numpy()
    elif isinstance(d, np.ndarray):
        return d
    else:
        return np.array(d)
