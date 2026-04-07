import numpy as np
import torch
import os
import cv2
from PIL import Image
from pathlib import Path
from typing import Iterable, List, Sequence
from inference.inference_util import segment_human_with_bbx





def _to_numpy(array_like) -> np.ndarray:
	if isinstance(array_like, np.ndarray):
		return array_like
	if isinstance(array_like, torch.Tensor):
		return array_like.detach().cpu().numpy()
	return np.asarray(array_like)


def segment_human_masks_from_normalized_boxes(
    image_paths: Sequence[str | Path],
    bbx_norm: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    sam2_model: str = "facebook/sam2-hiera-large",
    mask_save_dir: str | Path | None = None,
) -> List[np.ndarray]:
    """Segment human masks from normalized bbox prompts using SAM2."""
    image_paths = [str(p) for p in image_paths]
    if len(image_paths) == 0:
        return []

    boxes_xyxy = _to_numpy(bbx_norm).astype(np.float32)
    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise ValueError(f"bbx_norm must be shape (N, 4), but got {boxes_xyxy.shape}")
    if boxes_xyxy.shape[0] != len(image_paths):
        raise ValueError(f"image_paths and bbx_norm must have same length, got {len(image_paths)} and {boxes_xyxy.shape[0]}")

    boxes_xyxy = np.clip(boxes_xyxy, 0.0, 1.0)

    frames = []
    for path in image_paths:
        frame_bgr = cv2.imread(path)
        if frame_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    human_masks = segment_human_with_bbx(frames, boxes_xyxy, sam2_model=sam2_model, mask_save_dir=mask_save_dir,)
    masks_np = (human_masks[0].detach().cpu().numpy().astype(np.uint8)) * 255
    masks: List[np.ndarray] = [mask for mask in masks_np]

    return masks


def save_masks_to_png(mask_images: Iterable[np.ndarray], output_paths: Sequence[str | Path]) -> None:
	output_paths = [Path(p) for p in output_paths]
	masks = list(mask_images)
	if len(masks) != len(output_paths):
		raise ValueError(f"mask_images and output_paths must have same length, got {len(masks)} and {len(output_paths)}")

	for mask, out_path in zip(masks, output_paths):
		out_path.parent.mkdir(parents=True, exist_ok=True)
		Image.fromarray(mask.astype(np.uint8), mode="L").save(out_path)


def visualize_normalized_bboxes_to_dir(
    image_paths: Sequence[str | Path],
    bbx_norm_xyxy: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    boxes_xyxy = _to_numpy(bbx_norm_xyxy).astype(np.float32)
    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise ValueError(f"bbx_norm_xyxy must be shape (N, 4), but got {boxes_xyxy.shape}")
    if boxes_xyxy.shape[0] != len(image_paths):
        raise ValueError(f"image_paths and bbx_norm_xyxy must have same length, got {len(image_paths)} and {boxes_xyxy.shape[0]}")

    boxes_xyxy = np.clip(boxes_xyxy, 0.0, 1.0)
    for image_path, box in zip(image_paths, boxes_xyxy):
        image_path = str(image_path)
        img = cv2.imread(image_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box.tolist()
        x_min, x_max = (x1, x2) if x1 <= x2 else (x2, x1)
        y_min, y_max = (y1, y2) if y1 <= y2 else (y2, y1)
        px1, py1, px2, py2 = int(round(x_min * w)), int(round(y_min * h)), int(round(x_max * w)), int(round(y_max * h))
        px1, py1, px2, py2 = max(0, min(w - 1, px1)), max(0, min(h - 1, py1)), max(0, min(w - 1, px2)), max(0, min(h - 1, py2))
        vis = img.copy()
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.putText(vis, f"norm xyxy: [{x_min:.3f}, {y_min:.3f}, {x_max:.3f}, {y_max:.3f}]", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,)
        cv2.putText(vis, f"pixel xyxy: [{px1}, {py1}, {px2}, {py2}]", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,)
        out_name = os.path.basename(image_path)
        cv2.imwrite(str(output_dir / out_name), vis)

def segment_human(batch, vid):
    # segment all humans with SAM2 using the provided normalized bbox prompts
    image_paths = batch["images_path"]
    bbx = batch["bbx"]  # (F,4) in normalized xyxy format
    # /vast/projects/lingjie6/egocentric-video-model/boaoshi/eval_dataset/3DPW/imageFiles/courtyard_arguing_00
    prefix_path = "/".join(image_paths[0].split("/")[:-3])
    print("prefix path:", prefix_path)
    print("image paths:", image_paths[0])
    print("vid: ", vid)
    print("bbx:", os.path.basename(image_paths[0]).replace(".jpg", ".png"))
    print("SAM2 bbox prompt format: using normalized person boxes and saving one mask per frame")

    bbx_vis_dir = os.path.join(prefix_path, "bbox_vis", vid)
    visualize_normalized_bboxes_to_dir(image_paths, bbx, bbx_vis_dir)
    print("saved bbox visualizations to:", bbx_vis_dir)

    mask_paths = [os.path.join(prefix_path, "masks", vid, f"image_{i:05d}.png") for i in range(len(image_paths))]
    print("mask paths:", mask_paths)
    masks = segment_human_masks_from_normalized_boxes(
        image_paths,
        bbx,
        sam2_model="facebook/sam2-hiera-large",
        mask_save_dir=os.path.join(prefix_path, "masks", vid),
    )
    print("masks: ", masks[0].shape)
    batch["masks_path"] = mask_paths

def segment_human_sam3(batch, vid):
    # segment all humans with SAM3 using the provided normalized bbox prompts
    image_paths = batch["images_path"]
    bbx = batch["bbx"]  # (F,4) in normalized xyxy format
    prefix_path = "/".join(image_paths[0].split("/")[:-3])
    print("prefix path:", prefix_path)
    print("image paths:", image_paths[0])
    print("vid: ", vid)
    print("bbx:", os.path.basename(image_paths[0]).replace(".jpg", ".png"))
    print("SAM3 bbox prompt format: using normalized person boxes and saving one mask per frame")

    bbx_vis_dir = os.path.join(prefix_path, "bbox_vis_sam3", vid)
    visualize_normalized_bboxes_to_dir(image_paths, bbx, bbx_vis_dir)
    print("saved bbox visualizations to:", bbx_vis_dir)

    mask_paths = [os.path.join(prefix_path, "masks_sam3", vid, f"image_{i:05d}.png") for i in range(len(image_paths))]
    print("mask paths:", mask_paths)
    masks = segment_human_masks_from_normalized_boxes(
        image_paths,
        bbx,
        sam2_model="facebook/sam3-hiera-large",
        mask_save_dir=os.path.join(prefix_path, "masks_sam3", vid),
    )
    print("masks: ", masks[0].shape)
    batch["masks_path"] = mask_paths
