import argparse
import os
# from eval.dust3r.inference import inference
import torch
import numpy as np
import random
import logging
import sys
sys.path.append("/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR")  # Add parent directory to sys.path
sys.path.append("/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/inference")  # Add parent directory to sys.path

import torch.nn.functional as F
from omegaconf import OmegaConf
from inference_util import *

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Create handlers
    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler(os.path.join(output_dir, 'inference.log'), mode='w')
    
    # Create formatters and add it to handlers
    c_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    f_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)
    
    # Add handlers to the logger
    logger.addHandler(c_handler)
    logger.addHandler(f_handler)
    
    return logger

def paste_to_square(data_dict, target_size, edge_margin=4):
    images = data_dict["images"]          # [T, 3, 518, 392]
    masks = data_dict["human_masks"]      # [1, T, 518, 392]
    T, C, H, W = images.shape
    # Create new square images and masks
    square_images = torch.ones(
        (T, C, target_size, target_size), dtype=images.dtype, device=images.device
    )
    square_masks = torch.zeros(
        (1, T, target_size, target_size), dtype=masks.dtype, device=masks.device
    )
    valid_image_mask = torch.zeros(
        (T, target_size, target_size), dtype=torch.bool, device=images.device
    )
    # Paste original images and masks into the center of the square canvas
    x_offset = (target_size - W) // 2
    y_offset = (target_size - H) // 2
    square_images[:, :, y_offset:y_offset+H, x_offset:x_offset+W] = images
    square_masks[:, :, y_offset:y_offset+H, x_offset:x_offset+W] = masks
    # Remove the padded area and an extra border around the original image to
    # avoid edge artifacts / smoothing spillover.
    margin = max(0, int(edge_margin))
    inner_x1 = x_offset + min(margin, W // 2)
    inner_y1 = y_offset + min(margin, H // 2)
    inner_x2 = x_offset + W - min(margin, W // 2)
    inner_y2 = y_offset + H - min(margin, H // 2)
    if inner_x2 > inner_x1 and inner_y2 > inner_y1:
        valid_image_mask[:, inner_y1:inner_y2, inner_x1:inner_x2] = True
    # Update data_dict with new square images and masks
    data_dict["images"] = square_images
    data_dict["human_masks"] = square_masks
    data_dict["valid_image_mask"] = valid_image_mask

    if "K_fullimg" in data_dict:
        origin_size = data_dict["origin_size"]  # (H_img, W_img)
        # update K_fullimg to account for the new square canvas and the offset
        K_fullimg = data_dict["K_fullimg"]  # [T, 3, 3]
        # Scale focal lengths
        K_fullimg[:, 0, 0] = K_fullimg[:, 0, 0] * (target_size / origin_size[1])  # fx
        K_fullimg[:, 1, 1] = K_fullimg[:, 1, 1] * (target_size / origin_size[0])  # fy
        # Update principal points with offset and scaling
        K_fullimg[:, 0, 2] = K_fullimg[:, 0, 2] * (target_size / origin_size[1]) + x_offset  # cx
        K_fullimg[:, 1, 2] = K_fullimg[:, 1, 2] * (target_size / origin_size[0]) + y_offset  # cy
        data_dict["K_fullimg"] = K_fullimg
        


    # visualization for debugging
    # save as png file
    os.makedirs(f"inference_results_video/debug_pasted_images", exist_ok=True)
    for i in range(T):
        img = square_images[i].permute(1, 2, 0).cpu().numpy()
        img = (img * 255).astype(np.uint8)
        mask = square_masks[0, i].cpu().numpy().astype(np.uint8)
        combined = np.concatenate((img[:, :, ::-1], np.stack([mask]*3, axis=-1)), axis=1)
        cv2.imwrite(os.path.join("inference_results_video/debug_pasted_images", f"frame_{i:04d}.png"), combined)
        cv2.imwrite(os.path.join("inference_results_video/debug_pasted_images", f"image_{i:04d}.png"), img[:, :, ::-1])  # Convert RGB to BGR for OpenCV
        cv2.imwrite(os.path.join("inference_results_video/debug_pasted_images", f"mask_{i:04d}.png"), masks[0, i].cpu().numpy().astype(np.uint8))

    return data_dict

def smooth_translation_outliers(translations, window_size=30, sigma_thresh=3.5, min_abs_thresh=0.10):
    """
    Robustly smooth only outlier translation frames while preserving valid estimates.

    Args:
        translations: Tensor [S, 3]
        window_size: Odd window size for local robust statistics.
        sigma_thresh: Robust z-score threshold for outlier detection.
        min_abs_thresh: Minimum absolute distance (in translation units) from local median
                        before a frame can be marked as outlier.

    Returns:
        smoothed_translations: Tensor [S, 3]
    """
    if translations is None or translations.ndim != 2 or translations.shape[-1] != 3:
        return translations

    num_frames = translations.shape[0]
    if num_frames < 3:
        return translations

    if window_size % 2 == 0:
        window_size += 1
    half_window = window_size // 2

    smoothed = translations.clone()
    device = translations.device

    is_outlier = torch.zeros(num_frames, dtype=torch.bool, device=device)

    for idx in range(num_frames):
        start = max(0, idx - half_window)
        end = min(num_frames, idx + half_window + 1)

        window = translations[start:end]
        if window.shape[0] < 3:
            continue

        local_median = torch.median(window, dim=0).values
        diff_norm = torch.norm(window - local_median, dim=1)

        mad = torch.median(torch.abs(diff_norm - torch.median(diff_norm)))
        robust_scale = 1.4826 * mad

        distance_to_median = torch.norm(translations[idx] - local_median)

        if robust_scale < 1e-6:
            if distance_to_median > min_abs_thresh:
                is_outlier[idx] = True
        else:
            robust_z = distance_to_median / robust_scale
            if robust_z > sigma_thresh and distance_to_median > min_abs_thresh:
                is_outlier[idx] = True

    if not is_outlier.any():
        return smoothed

    valid_mask = ~is_outlier

    for idx in torch.where(is_outlier)[0].tolist():
        prev_idx = idx - 1
        while prev_idx >= 0 and not valid_mask[prev_idx]:
            prev_idx -= 1

        next_idx = idx + 1
        while next_idx < num_frames and not valid_mask[next_idx]:
            next_idx += 1

        if prev_idx >= 0 and next_idx < num_frames:
            alpha = (idx - prev_idx) / float(next_idx - prev_idx)
            smoothed[idx] = (1.0 - alpha) * smoothed[prev_idx] + alpha * smoothed[next_idx]
        elif prev_idx >= 0:
            smoothed[idx] = smoothed[prev_idx]
        elif next_idx < num_frames:
            smoothed[idx] = smoothed[next_idx]

    return smoothed

def smooth_translation_gaussian(translations, gaussian_sigma=14.0, window_size=60, sigma_thresh=3.5, min_abs_thresh=0.10):
    """
    First interpolates detected outlier frames (same logic as smooth_translation_outliers),
    then applies Gaussian smoothing across the full sequence.

    Args:
        translations: Tensor [S, 3]
        gaussian_sigma: Std-dev (in frames) for the Gaussian kernel applied to the full sequence.
        window_size, sigma_thresh, min_abs_thresh: forwarded to the outlier detector.

    Returns:
        smoothed_translations: Tensor [S, 3]
    """
    if translations is None or translations.ndim != 2 or translations.shape[-1] != 3:
        return translations

    num_frames = translations.shape[0]
    if num_frames < 3:
        return translations

    # Step 1: interpolate outlier frames
    interp = smooth_translation_outliers(
        translations,
        window_size=window_size,
        sigma_thresh=sigma_thresh,
        min_abs_thresh=min_abs_thresh,
    )

    # Step 2: build 1-D Gaussian kernel
    kernel_radius = int(4 * gaussian_sigma + 0.5)  # ~4-sigma truncation
    kernel_size = 2 * kernel_radius + 1
    x = torch.arange(kernel_size, dtype=interp.dtype, device=interp.device) - kernel_radius
    kernel = torch.exp(-0.5 * (x / gaussian_sigma) ** 2)
    kernel = kernel / kernel.sum()  # [K]

    # Step 3: apply per-axis 1-D convolution with reflect padding
    # interp: [S, 3]  ->  [1, 3, S] so conv1d groups=3 treats each axis independently
    signal = interp.T.unsqueeze(0)  # [1, 3, S]
    padded = F.pad(signal, (kernel_radius, kernel_radius), mode='reflect')  # [1, 3, S+pad]
    kernel_4d = kernel.view(1, 1, -1).expand(3, 1, -1).contiguous()  # [3, 1, K]
    smoothed_out = F.conv1d(padded, kernel_4d, groups=3)  # [1, 3, S]
    smoothed_out = smoothed_out.squeeze(0).T  # [S, 3]

    return smoothed_out

def thin_human_masks(masks, kernel_size=5, iterations=1):
    """
    Morphologically erode human masks to make regions thinner and reduce
    accidental background inclusion.

    Args:
        masks: Tensor [1, T, H, W] (or [B, T, H, W]) with values in {0,1} or {0,255}.
        kernel_size: Odd erosion kernel size.
        iterations: Number of erosion iterations.

    Returns:
        Tensor with same shape as input, values in float {0,1}.
    """
    if masks is None:
        return masks
    if kernel_size <= 1 or iterations <= 0:
        return (masks > 0).float()

    if kernel_size % 2 == 0:
        kernel_size += 1

    # Support masks in [0,1] or [0,255]
    threshold = 127.5 if masks.max() > 1.5 else 0.5
    mask_bin = (masks > threshold).float()

    b, t, h, w = mask_bin.shape
    x = mask_bin.view(b * t, 1, h, w)
    pad = kernel_size // 2

    # Erosion via max-pooling on inverse mask: erode(x) = 1 - dilate(1 - x)
    for _ in range(iterations):
        x = 1.0 - F.max_pool2d(1.0 - x, kernel_size=kernel_size, stride=1, padding=pad)

    x = x.view(b, t, h, w)
    return x

def post_process_results(results, smoothing_mode=2):
    extrinsics = results['extrinsics'] # [S, 4, 4]
    pred_intrinsics = results['pred_intrinsics'] # [S, 3, 3]

    pred_betas = results['pred_betas'] # [S, 10]
    pred_pose_cam_aa = results['pred_pose_aa'] # [S, 165]
    pred_trans_cam = results['pred_trans_cam'] # [S, 3]
    pred_trans_world = results['pred_trans_world'] # [S, 3]
    pred_pose_world_aa = results['pred_pose_world_aa']  # [S, 165]

    # smoothing_mode=0: no smoothing
    # smoothing_mode=1: outlier-only interpolation (preserves valid frames exactly)
    # smoothing_mode=2: outlier interpolation + full-sequence Gaussian smoothing
    # if smoothing_mode == 1:
    #     pred_trans_cam = smooth_translation_outliers(pred_trans_cam)
    #     pred_trans_world = smooth_translation_outliers(pred_trans_world)
    # elif smoothing_mode == 2:
    #     pred_trans_cam = smooth_translation_gaussian(pred_trans_cam)
    #     pred_trans_world = smooth_translation_gaussian(pred_trans_world)

    # outputs = []
    # outputs["pred_smpl_params_incam"] = {
    #     "body_pose": decode_dict["body_pose"],  # (B, L, 63)
    #     "betas": decode_dict["betas"],  # (B, L, 10)
    #     "global_orient": decode_dict["global_orient"],  # (B, L, 3)
    #     "transl": compute_transl_full_cam(model_output["pred_cam"], inputs["bbx_xys"], inputs["K_fullimg"]),
    # }
    # outputs["pred_smpl_params_global"] = {
    #     "body_pose": decode_dict["body_pose"],  # (B, L, 63)
    #     "betas": decode_dict["betas"],  # (B, L, 10)
    #     "global_orient": decode_dict["global_orient"],  # (B, L, 3)
    #     "transl": compute_transl_full_cam(model_output["pred_cam"], inputs["bbx_xys"], inputs["K_fullimg"]),
    # }

    # results_new = {
    #     "smpl_params_global": {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()},
    #     "smpl_params_incam": {k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()},
    #     "K_fullimg": data["K_fullimg"],
    #     "net_outputs": outputs,
    # }
    # -------- camera space ----------
    smpl_incam = {
        "global_orient": pred_pose_cam_aa[:, :3],     # (S,3)
        "body_pose": pred_pose_cam_aa[:, 3:66],       # (S,63)
        "betas": pred_betas,                          # (S,10)
        "transl": pred_trans_cam                      # (S,3)
    }

    # -------- world space ----------
    smpl_global = {
        "global_orient": pred_pose_world_aa[:, :3],
        "body_pose": pred_pose_world_aa[:, 3:66],
        "betas": pred_betas,
        "transl": pred_trans_world
    }

    outputs = {
        "pred_smpl_params_incam": smpl_incam,
        "pred_smpl_params_global": smpl_global,
        "pred_intrinsics": pred_intrinsics,
        "human_masks": results['human_masks'],  # [1, S, H, W]
    }

    results_new = {
        "smpl_params_global": smpl_global,
        "smpl_params_incam": smpl_incam,
        "K_fullimg": pred_intrinsics,
        "extrinsics": extrinsics,
        "net_outputs": outputs,
        "point_map": results['point_map'],
    }

    return results_new

def inference_sequence(
    model,
    batch,
    target_size=518,
    device="cuda",
    chunk_size=30,
    use_gt_intri=False,
    fix_cam=False,
    return_human_world_points=False,
    mask_erode_kernel=5,
    mask_erode_iters=1,
    model_type="vggt"
):
    # input: 
    # batch: {
    #     "length": (1, ),
    #     "kp2d": (1, F, 3)
    #     "bbx_xys": (1, F, 3)
    #     "K_fullimg": (1, F, 3, 3)
    #     "cam_angvel": (1, F, 3)
    #     "images_path": (1, F)
    # }
    # return: 
    # pred = {
    #     "smpl_params_global": {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()},
    #     "smpl_params_incam": {k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()},
    #     "K_fullimg": data["K_fullimg"],
    #     "net_outputs": outputs,  # intermediate outputs
    # }

    data_dict = process_images_list(batch["images_path"], batch["bbx"], batch["masks_path"], model_type=model_type)
    data_dict["seq_name"] = "seq_name_placeholder"  # You can replace this with actual sequence name if available
    images = data_dict["images"].to(device)          # [T, 3, 518, 392]
    masks = data_dict["human_masks"].to(device)      # [1, T, 1920, 1440]
    # masks = thin_human_masks(masks, kernel_size=mask_erode_kernel, iterations=mask_erode_iters)
    if "K_fullimg" in batch and use_gt_intri:
        data_dict["K_fullimg"] = batch["K_fullimg"]

    T, _, H_img, W_img = images.shape
    masks_resized = F.interpolate(masks.float(), size=(H_img, W_img), mode="nearest")
    data_dict["human_masks"] = masks_resized  # [1, T, 518, 392]
    paste_to_square(data_dict, target_size=target_size)  # Paste to square and update data_dict
    # Run inference
    if model_type == "vggt":
        results = run_inference(model, data_dict, device, chunk_size, use_gt_intri=use_gt_intri, fix_cam=fix_cam)
    elif model_type == "unish":
        results = run_inference_unish(model, data_dict, device, chunk_size)
    results_processed = post_process_results(results, smoothing_mode=2)
    if return_human_world_points:
        valid_points_cam_list, valid_points_world_list = extract_human_points_from_results(results)
        results_processed["net_outputs"]["valid_human_points_cam_list"] = valid_points_cam_list
        results_processed["net_outputs"]["valid_human_points_world_list"] = valid_points_world_list
    return results_processed
    
def load_masks(masks_path_root):
    masks_path = sorted([os.path.join(masks_path_root, f) for f in os.listdir(masks_path_root) if f.endswith(".png")])
    masks = []
    for mask_path in masks_path:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # [H, W], values in [0,255]
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float() / 255.0  # [1, H, W], values in [0,1]
        masks.append(mask_tensor)
    masks = torch.stack(masks, dim=0)  # [T, 1, H, W]
    masks = masks.permute(1, 0, 2, 3)  # [1, T, H, W]
    return masks


def main():
    parser = argparse.ArgumentParser(description="Video Inference Script")
    parser.add_argument("--video_path", type=str, required=True, help="Path to the input video file or directory containing images")
    parser.add_argument("--fps", type=float, default=6.0, help="Target FPS for frame extraction (default: 30.0)")
    parser.add_argument("--original_fps", type=float, default=30.0, help="Original FPS of the image sequence (default: 30.0, used only for directory input)")
    parser.add_argument("--target_size", type=int, default=518, help="Target size for frame processing (default: 518)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/unish_release.safetensors", help="Path to the model checkpoint")
    parser.add_argument("--cfg", type=str, default="training/config/default.yaml", help="Path to the model configure")
    parser.add_argument("--output_dir", type=str, default="inference_results_video", help="Output directory for results")
    parser.add_argument("--body_models_path", type=str, default="/vast/projects/lingjie6/egocentric-video-model/boaoshi/baseline/PromptHMR/data/body_models", help="Path to SMPL body models")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run inference on")
    parser.add_argument("--save_results", action="store_true", default=True, help="Save additional results including smpl_points_for_camera (default: True)")
    parser.add_argument("--chunk_size", type=int, default=30, help="Number of frames to process in each chunk during inference (default: 30)")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use for inference (default: 0)")
    parser.add_argument("--camera_mode", type=str, default="fixed", choices=["predicted", "fixed"], help="Camera mode: 'predicted' uses model-predicted camera parameters, ""'fixed' uses a fixed camera angle (default: predicted)")
    parser.add_argument("--human_idx", type=int, default=0, help="Human index to process (default: 0)")
    parser.add_argument("--start_idx", type=int, default=None, help="Start frame index for processing (default: None, process from beginning)")
    parser.add_argument("--end_idx", type=int, default=None, help="End frame index for processing (default: None, process to end)")
    parser.add_argument("--bbox_scale", type=float, default=1.0, help="Scale factor for bounding box size (default: 1.0)")
    parser.add_argument("--conf_thres", type=float, default=1.0, help="Confidence threshold for point cloud generation (default: 0.1)")
    parser.add_argument("--model_type", type=str, default="vggt", help="Type of the model to use (default: unish)")
    # New arguments
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--yolo_ckpt", type=str, default="ckpts/yolo11n.pt", help="Path to YOLO checkpoint")
    parser.add_argument("--sam2_model", type=str, default="facebook/sam2-hiera-large", help="SAM2 model name or path")
    parser.add_argument("--mask_erode_kernel", type=int, default=5, help="Odd kernel size for human mask erosion (default: 5)")
    parser.add_argument("--mask_erode_iters", type=int, default=6, help="Number of human mask erosion iterations (default: 1)")

    args = parser.parse_args()

    # Setup seed
    setup_seed(args.seed)

    # Setup logging
    logger = setup_logging(args.output_dir)

    # Setup device
    if torch.cuda.is_available():
        if args.device == "cuda":
            # Use specified GPU ID
            device = torch.device(f"cuda:{args.gpu_id}")
            # Set the current CUDA device
            torch.cuda.set_device(args.gpu_id)
            logger.info(f"Using GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
        else:
            device = torch.device(args.device)
    else:
        device = torch.device("cpu")
        logger.info("CUDA not available, using CPU")

    logger.info(f"Using device: {device}")

    # Load model
    logger.info("Loading model...")
    if args.model_type == "vggt":
        cfg = OmegaConf.load(args.cfg)
        model = load_model(args.checkpoint, cfg.model.cfg)
        model = model.to(device)
        model.eval()
    else:
        model = load_model(args.checkpoint, None, model_type=args.model_type)
        model = model.to(device)
        model.eval()

    # Process video
    logger.info(f"Processing video: {args.video_path}")
    data_dict = process_video(
        args.video_path, args.fps, args.human_idx, downsample_rate=1, target_size=args.target_size,
        bbox_scale=args.bbox_scale, start_idx=args.start_idx, end_idx=args.end_idx, 
        original_fps=args.original_fps,
        yolo_ckpt=args.yolo_ckpt, sam2_model=args.sam2_model
    )
    images = data_dict["images"]          # [T, 3, 518, 392]
    masks = data_dict["human_masks"].float()      # [1, T, 1920, 1440]
    # masks = thin_human_masks(masks, kernel_size=args.mask_erode_kernel, iterations=args.mask_erode_iters)
    masks = masks.float() * 255.0
    # mask_path = args.video_path.replace("images", "masks")
    # masks = load_masks(mask_path) * 255.0
    # masks = masks[:, ::int(args.original_fps / args.fps), :, :]  # Downsample masks to match target FPS
    # print("masks after loading: ", masks.shape, masks.min(), masks.max())

    T, _, H_img, W_img = images.shape
    masks_resized = F.interpolate(masks.float(), size=(H_img, W_img), mode="nearest")
    data_dict["human_masks"] = masks_resized  # [1, T, 518, 392]
    paste_to_square(data_dict, target_size=args.target_size)  # Paste to square and update data_dict
    # Run inference
    results = run_inference(model, data_dict, device, args.chunk_size)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    viz_scene_point_clouds, viz_smpl_meshes, viz_scene_only_point_clouds, smpl_points_for_camera = generate_mixed_geometries_in_memory(
        results, args.body_models_path, fps=args.fps, conf_thres=args.conf_thres
    )
    
    use_predicted_camera = (args.camera_mode == "predicted")
    logger.info(f"Using {args.camera_mode} camera mode")

    original_rgb_images = results['rgb_images']

    if original_rgb_images is not None:
        if hasattr(original_rgb_images, 'permute'):  # It's a torch tensor
            original_rgb_images = original_rgb_images.permute(0, 2, 3, 1).cpu().numpy()  # [S, H, W, 3]
        elif not isinstance(original_rgb_images, np.ndarray):
            original_rgb_images = np.array(original_rgb_images)

        # Ensure proper data type and range
        if original_rgb_images.max() <= 1.0:
            original_rgb_images = (original_rgb_images * 255).astype(np.uint8)

    original_human_boxes = data_dict['human_boxes']

    run_visualization(viz_scene_point_clouds, viz_smpl_meshes, smpl_points_for_camera,
                                    args.output_dir, results['seq_name'],
                                    fps=args.fps,  # Use original fps
                                    rgb_images=original_rgb_images,
                                    human_boxes=original_human_boxes,
                                    chunk_size=args.chunk_size,  # Use original chunk size
                                    results=results,
                                    use_predicted_camera=use_predicted_camera,
                                    scene_only_point_clouds=viz_scene_only_point_clouds,
                                    conf_thres=args.conf_thres)

    if args.save_results:

        logger.info("Creating SMPL meshes per frame...")
        save_smpl_meshes_per_frame(results, args.output_dir, args.body_models_path)

        logger.info("Saving scene point clouds (without human)...")
        save_scene_only_point_clouds(viz_scene_only_point_clouds, args.output_dir, results['seq_name'])

        logger.info("Saving human point clouds...")
        save_human_point_clouds(viz_scene_point_clouds, viz_scene_only_point_clouds, args.output_dir, results['seq_name'], results)

        logger.info("Saving camera parameters per frame...")
        save_camera_parameters_per_frame(results, args.output_dir, results['seq_name'])

    logger.info(f"Inference completed! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

# python inference/inference.py --video_path test_imgs/example_video.mp4 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_17_only_smplx_decoder_fintune_full_smplx_loss_loss_2d_joints_with_gt_camera/ckpts/checkpoint_250.pt

# python inference/inference.py --video_path test_imgs/downtown_arguing_00 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_31_train_vggt_backbone_scannet_tartanair_weighted/ckpts/checkpoint_14.pt --cfg training/config/default_vggt_pretrain_densepose_with_scannet.yaml
# python inference/inference.py --video_path test_imgs/test_set3 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo/ckpts/checkpoint_45.pt --cfg training/config/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo.yaml
# python inference/inference.py --video_path test_imgs/test_set3 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo_mask_vggt_feature/ckpts/checkpoint_45.pt --cfg training/config/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo_mask_vggt_feature.yaml

# python inference/inference.py --video_path test_imgs/downtown_crossStreets_00 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_29_train_smplx_decoder/ckpts/checkpoint_15.pt --cfg training/config/default_smplx_decoder.yaml

# python inference/inference.py --video_path test_imgs/example_video.mp4 --checkpoint training/logs/exp_07_only_variant_densepose_pretrain/ckpts/checkpoint_20.pt --cfg training/config/default.yaml
# python inference/inference.py --video_path test_imgs/example_video.mp4 --checkpoint training/logs/exp_12_only_variant_with_smplx_no_vertices_loss_plus_2d_loss/ckpts/checkpoint_160.pt --cfg training/config/default.yaml
# python inference/inference.py --video_path test_imgs/example_video.mp4 --checkpoint training/logs/exp_17_only_smplx_decoder_fintune_full_smplx_loss_loss_2d_joints_with_gt_camera/ckpts/checkpoint_250.pt --cfg training/config/default.yaml
# python inference/inference.py --video_path test_imgs/example_video.mp4 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/pretrained_model/vggt/model.pt
# python inference/inference.py --video_path test_imgs/multi_human --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/pretrained_model/vggt/model.pt --human_idx 1
# python inference/inference.py --video_path test_imgs/test_imgs_6fps/seq_000000 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_21_vggt_phmr_896to518/ckpts/checkpoint_60.pt
# python inference/inference.py --video_path test_imgs/test_imgs_6fps/seq_000000 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_23_not_load_smpl_decoder/ckpts/checkpoint_30.pt
# python inference/inference.py --video_path test_imgs/test_imgs_6fps/seq_000000 --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_24_load_smpl_decoder_logit/ckpts/checkpoint_30.pt
# tar -czvf seq_000000.tar.gz -C /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/inference_results_video seq_000000
# tar -xvzf seq_000000.tar.gz

# CUDA_LAUNCH_BLOCKING=1 python demo.py --model_path src/human3r_896L.pth \
#     --size 512 --seq_path /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/test_imgs/example_video.mp4 \
#     --subsample 1 --vis_threshold 2 \
#     --downsample_factor 1 --reset_interval 100

# CUDA_VISIBLE_DEVICES=0 python demo.py --model_path src/human3r_896L.pth \
#     --size 512 --seq_path /home/boaoshi/baseline/Human3R/examples/example_video.mp4 \
#     --subsample 1 --use_ttt3r --vis_threshold 2 \
#     --downsample_factor 1 --reset_interval 100
# /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_23_not_load_smpl_decoder/rgb_images/rgb_epoch14_step1700_view3.png
# python scripts/demo_phmr.py --image /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_23_not_load_smpl_decoder/rgb_images/rgb_epoch14_step1700_view3.png

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --model_ckpt_path "checkpoints/unish_release.safetensors" \
#     --model_type "unish"

# python inference/inference.py \
#     --video_path test_imgs/test_imgs_6fps/seq_000000 \
#     --checkpoint checkpoints/unish_release.safetensors \
#     --model_type "unish"