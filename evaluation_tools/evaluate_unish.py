import hydra
import os
import cv2
import json
from datetime import datetime
from omegaconf import DictConfig, OmegaConf
import sys
import torch
import numpy as np
sys.path.append("/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR")  # Add parent directory to sys.path

# # Dataset
# import hmr4d.dataset.pure_motion.amass
# import hmr4d.dataset.emdb.emdb_motion_test
# import hmr4d.dataset.rich.rich_motion_test
# import hmr4d.dataset.threedpw.threedpw_motion_test
# import hmr4d.dataset.threedpw.threedpw_motion_train
# import hmr4d.dataset.bedlam.bedlam
# import hmr4d.dataset.h36m.h36m
# # Metric
# import hmr4d.model.gvhmr.callbacks.metric_emdb
# import hmr4d.model.gvhmr.callbacks.metric_rich
# import hmr4d.model.gvhmr.callbacks.metric_3dpw

from hmr4d.utils.smplx_utils import make_smplx

from hmr4d.dataset.threedpw.threedpw_motion_test import ThreedpwSmplFullSeqDataset
from hmr4d.dataset.emdb.emdb_motion_test import EmdbSmplFullSeqDataset
from hmr4d.dataset.rich.rich_motion_test import RichSmplFullSeqDataset

from hmr4d.model.gvhmr.callbacks.metric_3dpw import ThreeDPWMetricMocap
from hmr4d.model.gvhmr.callbacks.metric_emdb import EMDBMetricMocap
from hmr4d.model.gvhmr.callbacks.metric_rich import RichMetricMocap

from inference.inference import inference_sequence
from inference.inference_util import load_model, segment_human_with_bbx

class VGGTLightningWrapper():

    def __init__(self, model, device="cuda"):
        super().__init__()
        self.device = device
        # instantiate your original model
        self.model = model.to(device)

    @torch.no_grad()
    def predict(self, batch, use_gt_intri=False, static_cam=False, return_human_world_points=False):
        """auto add batch dim
        data: {
            "length": int, or Torch.Tensor,
            "kp2d": (F, 3)
            "bbx": (F, 3)
            "K_fullimg": (F, 3, 3)
            "cam_angvel": (F, 3)
            "images_path": (F, )
        }
        """
        # batch.setdefault("masks_path", None)
        # batch["length"] = 30
        # batch["kp2d"] = batch["kp2d"][:30]
        # batch["bbx"] = batch["bbx"][:30]
        # batch["K_fullimg"] = batch["K_fullimg"][:30]
        # batch["cam_angvel"] = batch["cam_angvel"][:30]
        # batch["images_path"] = batch["images_path"][:30]
        # batch["masks_path"] = batch["masks_path"][:30]
        # batch["mask"] = batch["mask"][:30]
        pred = inference_sequence(self.model, batch, device=self.device, use_gt_intri=use_gt_intri, fix_cam=static_cam, return_human_world_points=return_human_world_points, model_type="unish")
        return pred

import os
import cv2
import torch


def _compute_metrics_avg(metric_aggregator):
    metrics_avg = {}
    for key, seq_dict in metric_aggregator.items():
        if len(seq_dict) == 0:
            continue
        metrics_avg[key] = float(np.concatenate(list(seq_dict.values())).mean())
    return metrics_avg


def _eval_results_dir(model_type, save_root_dir=None):
    if save_root_dir is None:
        eval_root = os.path.dirname(os.path.abspath(__file__))
        save_root_dir = os.path.join(eval_root, "eval_results")
    output_dir = os.path.join(save_root_dir, model_type)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _progress_path(dataset_name, model_type, save_root_dir=None):
    return os.path.join(_eval_results_dir(model_type, save_root_dir), f"{dataset_name}_progress.json")


def _serialize_metric_aggregator(metric_aggregator):
    serialized = {}
    for key, seq_dict in metric_aggregator.items():
        serialized[key] = {vid: np.asarray(val).tolist() for vid, val in seq_dict.items()}
    return serialized


def _deserialize_metric_aggregator(serialized):
    deserialized = {}
    for key, seq_dict in serialized.items():
        deserialized[key] = {vid: np.asarray(val) for vid, val in seq_dict.items()}
    return deserialized


def _save_progress(dataset_name, metric_aggregator, model_type, save_root_dir=None):
    payload = {
        "dataset": dataset_name,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "metrics_per_seq": _serialize_metric_aggregator(metric_aggregator),
    }
    completed_vids = set()
    for seq_dict in metric_aggregator.values():
        completed_vids.update(seq_dict.keys())
    payload["completed_vids"] = sorted(completed_vids)

    file_path = _progress_path(dataset_name, model_type, save_root_dir)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved evaluation progress to: {file_path}")


def _load_progress(dataset_name, model_type, save_root_dir=None):
    file_path = _progress_path(dataset_name, model_type, save_root_dir)
    if not os.path.exists(file_path):
        return {}, set()

    with open(file_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if payload.get("dataset") != dataset_name:
        return {}, set()

    metrics_per_seq = payload.get("metrics_per_seq", {})
    completed_vids = set(payload.get("completed_vids", []))
    if not completed_vids:
        for seq_dict in metrics_per_seq.values():
            completed_vids.update(seq_dict.keys())

    return _deserialize_metric_aggregator(metrics_per_seq), completed_vids


def _apply_loaded_metrics(metric_aggregator, loaded_metrics):
    for key in metric_aggregator.keys():
        if key in loaded_metrics:
            metric_aggregator[key].update(loaded_metrics[key])


def _save_eval_results(dataset_name, metric, model_type, save_root_dir=None):
    output_dir = _eval_results_dir(model_type, save_root_dir)

    metrics_avg = _compute_metrics_avg(metric.metric_aggregator)
    payload = {
        "dataset": dataset_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics_avg": metrics_avg,
    }
    file_path = os.path.join(output_dir, f"{dataset_name}_results.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved evaluation results to: {file_path}")


def preprocess_bbx_3dpw(batch):
    target_w_params = {k: v for k, v in batch["smpl_params"].items()}
    gender = batch["gender"]
    target_w_output = smpl[gender](**target_w_params)
    verts_w = target_w_output.vertices        # (F, V, 3)
    K = batch["K_fullimg"]                    # (F,3,3)
    T_w2c = batch["T_w2c"]                    # (F,4,4)
    image_paths = batch["images_path"]
    F, V, _ = verts_w.shape
    # 1. world -> camera
    ones = torch.ones(F, V, 1, device=verts_w.device)
    verts_h = torch.cat([verts_w, ones], dim=-1)      # (F,V,4)
    verts_cam = torch.matmul(T_w2c.unsqueeze(1), verts_h.unsqueeze(-1)).squeeze(-1)[..., :3] # (F,V,3)
    # 2. camera -> image projection
    verts_img = torch.matmul(K.unsqueeze(1), verts_cam.unsqueeze(-1)).squeeze(-1) # (F,V,3)
    verts_img = verts_img[..., :2] / verts_img[..., 2:3]   # (F,V,2)
    xs, ys = verts_img[..., 0], verts_img[..., 1]
    # 3. bbox from projected vertices
    x1, y1, x2, y2 = xs.min(dim=1).values, ys.min(dim=1).values, xs.max(dim=1).values, ys.max(dim=1).values
    # 4. enlarge bbox by 1.1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * 1.1, (y2 - y1) * 1.1
    x1, x2, y1, y2 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    # clamp bbox to image bounds
    # image width / height from camera intrinsics
    # image size from intrinsics
    W, H = 2 * K[:, 0, 2], 2 * K[:, 1, 2]
    # expand to match bbox shape
    W, H = W.unsqueeze(1), H.unsqueeze(1)
    bbx = torch.stack([x1, y1, x2, y2], dim=1)
    bbx_norm = torch.stack([x1 / W.squeeze(), y1 / H.squeeze(), x2 / W.squeeze(), y2 / H.squeeze()], dim=1)
    bbx_norm = torch.clamp(bbx_norm, 0.0, 1.0)
    batch["bbx"] = bbx_norm
    # visualization (only part with loop)
    # save_dir = "visualize_bbx"
    # os.makedirs(save_dir, exist_ok=True)
    # for i, path in enumerate(image_paths):
    #     img = cv2.imread(path)
    #     if img is None: continue
    #     x1, y1, x2, y2 = bbx[i].int()
    #     cv2.rectangle(img, (x1.item(), y1.item()), (x2.item(), y2.item()), (0,255,0), 3)
    #     cv2.imwrite(os.path.join(save_dir, f"{i:05d}.jpg"), img)
    # print("Visualization saved to:", save_dir)
    return batch


def preprocess_bbx_emdb(batch):
    target_w_params = {k: v for k, v in batch["smpl_params"].items()}
    gender = batch["gender"]
    target_w_output = smpl[gender](**target_w_params)
    verts_w = target_w_output.vertices        # (F, V, 3)
    K = batch["K_fullimg"]                    # (F,3,3)
    T_w2c = batch["T_w2c"]                    # (F,4,4)
    image_paths = batch["images_path"]
    F, V, _ = verts_w.shape
    # 1. world -> camera
    ones = torch.ones(F, V, 1, device=verts_w.device)
    verts_h = torch.cat([verts_w, ones], dim=-1)      # (F,V,4)
    verts_cam = torch.matmul(T_w2c.unsqueeze(1), verts_h.unsqueeze(-1)).squeeze(-1)[..., :3] # (F,V,3)
    # 2. camera -> image projection
    verts_img = torch.matmul(K.unsqueeze(1), verts_cam.unsqueeze(-1)).squeeze(-1) # (F,V,3)
    verts_img = verts_img[..., :2] / verts_img[..., 2:3]   # (F,V,2)
    xs, ys = verts_img[..., 0], verts_img[..., 1]
    # 3. bbox from projected vertices
    x1, y1, x2, y2 = xs.min(dim=1).values, ys.min(dim=1).values, xs.max(dim=1).values, ys.max(dim=1).values
    # 4. enlarge bbox by 1.1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * 1.1, (y2 - y1) * 1.1
    x1, x2, y1, y2 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    # clamp bbox to image bounds
    # image width / height from camera intrinsics
    # image size from intrinsics
    W, H = 2 * K[:, 0, 2], 2 * K[:, 1, 2]
    # expand to match bbox shape
    W, H = W.unsqueeze(1), H.unsqueeze(1)
    bbx = torch.stack([x1, y1, x2, y2], dim=1)
    bbx_norm = torch.stack([x1 / W.squeeze(), y1 / H.squeeze(), x2 / W.squeeze(), y2 / H.squeeze()], dim=1)
    bbx_norm = torch.clamp(bbx_norm, 0.0, 1.0)
    batch["bbx"] = bbx_norm
    # visualization (only part with loop)
    # save_dir = "visualize_bbx"
    # os.makedirs(save_dir, exist_ok=True)
    # for i, path in enumerate(image_paths):
    #     img = cv2.imread(path)
    #     if img is None: continue
    #     x1, y1, x2, y2 = bbx[i].int()
    #     cv2.rectangle(img, (x1.item(), y1.item()), (x2.item(), y2.item()), (0,255,0), 3)
    #     cv2.imwrite(os.path.join(save_dir, f"{i:05d}.jpg"), img)
    # print("Visualization saved to:", save_dir)
    return batch


def preprocess_bbx_RICH(batch):
    target_w_params = {k: v for k, v in batch["smpl_params"].items()}
    gender = batch["gender"]
    target_w_output = smplx_model[gender](**target_w_params)
    verts_w = target_w_output.vertices        # (F, V, 3)
    F, V, _ = verts_w.shape
    K = batch["K_fullimg"]                    # (3,3)
    T_w2c = batch["T_w2c"].unsqueeze(0).repeat(F, 1, 1)                    # (4,4)
    image_paths = batch["images_path"]
    # 1. world -> camera
    ones = torch.ones(F, V, 1, device=verts_w.device)
    verts_h = torch.cat([verts_w, ones], dim=-1)      # (F,V,4)
    verts_cam = torch.matmul(T_w2c.unsqueeze(1), verts_h.unsqueeze(-1)).squeeze(-1)[..., :3] # (F,V,3)
    # 2. camera -> image projection
    verts_img = torch.matmul(K.unsqueeze(1),verts_cam.unsqueeze(-1)).squeeze(-1) # (F,V,3)
    verts_img = verts_img[..., :2] / verts_img[..., 2:3]   # (F,V,2)
    xs, ys = verts_img[..., 0], verts_img[..., 1]
    # 3. bbox from projected vertices
    x1, y1, x2, y2 = xs.min(dim=1).values, ys.min(dim=1).values, xs.max(dim=1).values, ys.max(dim=1).values
    # 4. enlarge bbox by 1.1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * 1.1, (y2 - y1) * 1.1
    x1, x2, y1, y2 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    # clamp bbox to image bounds
    # image width / height from camera intrinsics
    # image size from intrinsics
    W, H = 2 * K[:, 0, 2], 2 * K[:, 1, 2]
    # expand to match bbox shape
    W, H = W.unsqueeze(1), H.unsqueeze(1)
    bbx = torch.stack([x1, y1, x2, y2], dim=1)
    bbx_norm = torch.stack([x1 / W.squeeze(), y1 / H.squeeze(), x2 / W.squeeze(), y2 / H.squeeze()], dim=1)
    # clamp to [0,1]
    bbx_norm = torch.clamp(bbx_norm, 0.0, 1.0)
    batch["bbx"] = bbx_norm
    
    # visualization (only part with loop)
    # save_dir = "visualize_bbx"
    # os.makedirs(save_dir, exist_ok=True)
    # for i, path in enumerate(image_paths):
    #     img = cv2.imread(path)
    #     if img is None: continue
    #     x1, y1, x2, y2 = bbx[i].int()
    #     cv2.rectangle(img, (x1.item(), y1.item()), (x2.item(), y2.item()), (0,255,0), 3)
    #     cv2.imwrite(os.path.join(save_dir, f"{i:05d}.jpg"), img)
    # print("Visualization saved to:", save_dir)
    return batch


from PIL import Image
from pathlib import Path
from typing import Iterable, List, Sequence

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
        raise ValueError(
            f"image_paths and bbx_norm must have same length, got {len(image_paths)} and {boxes_xyxy.shape[0]}"
        )

    boxes_xyxy = np.clip(boxes_xyxy, 0.0, 1.0)

    frames = []
    for path in image_paths:
        frame_bgr = cv2.imread(path)
        if frame_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    human_masks = segment_human_with_bbx(
        frames,
        boxes_xyxy,
        sam2_model=sam2_model,
        mask_save_dir=mask_save_dir,
    )
    masks_np = (human_masks[0].detach().cpu().numpy().astype(np.uint8)) * 255
    masks: List[np.ndarray] = [mask for mask in masks_np]

    return masks


def save_masks_to_png(mask_images: Iterable[np.ndarray], output_paths: Sequence[str | Path]) -> None:
	output_paths = [Path(p) for p in output_paths]
	masks = list(mask_images)
	if len(masks) != len(output_paths):
		raise ValueError(
			f"mask_images and output_paths must have same length, got {len(masks)} and {len(output_paths)}"
		)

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
        raise ValueError(
            f"image_paths and bbx_norm_xyxy must have same length, got {len(image_paths)} and {boxes_xyxy.shape[0]}"
        )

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

        px1 = int(round(x_min * w))
        py1 = int(round(y_min * h))
        px2 = int(round(x_max * w))
        py2 = int(round(y_max * h))
        px1 = max(0, min(w - 1, px1))
        py1 = max(0, min(h - 1, py1))
        px2 = max(0, min(w - 1, px2))
        py2 = max(0, min(h - 1, py2))

        vis = img.copy()
        cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"norm xyxy: [{x_min:.3f}, {y_min:.3f}, {x_max:.3f}, {y_max:.3f}]",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"pixel xyxy: [{px1}, {py1}, {px2}, {py2}]",
            (10, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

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

    
if __name__ == "__main__":
    eval_dataset = "3dpw"  # or "emdb"
    model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_45_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature.yaml"
    model_cfg = OmegaConf.load(model_cfg_path)
    checkpoint_path = "checkpoints/unish_release.safetensors"
    model_type = "unish"
    save_root_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results")
    model = load_model(checkpoint_path, cfg=None, model_type=model_type)
    pl_model = VGGTLightningWrapper(model)
    
    if eval_dataset == "3dpw":
        dataset = ThreedpwSmplFullSeqDataset()
        metric = ThreeDPWMetricMocap()
        smplx = make_smplx("supermotion_EVAL3DPW")
        smpl = {"male": make_smplx("smpl", gender="male"), "female": make_smplx("smpl", gender="female")}
        J_regressor = torch.load("hmr4d/utils/body_model/smpl_3dpw14_J_regressor_sparse.pt").to_dense()
        J_regressor24 = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
        loaded_metrics, done_vids = _load_progress("3dpw", model_type, save_root_dir)
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming 3dpw evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx_3dpw(batch)
            print("vid: ", vid)
            print("images_path: ", batch["images_path"][0])
            # vid:  downtown_car_00_0
            # images_path:  /vast/projects/lingjie6/egocentric-video-model/boaoshi/eval_dataset/3DPW/imageFiles/downtown_car_00/image_00000.jpg
            batch["masks_path"] = [path.replace("imageFiles", "masks").replace(vid[:-2], vid).replace(".jpg", ".png") for path in batch["images_path"]]
            # segment_human(batch, vid)
            # continue
            pred = pl_model.predict(batch, return_human_world_points=True)
            # dict_keys(['smpl_params_global', 'smpl_params_incam', 'K_fullimg', 'extrinsics', 'net_outputs'])
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress("3dpw", metric.metric_aggregator, model_type, save_root_dir)
            _save_eval_results("3dpw", metric, model_type, save_root_dir)

        _save_eval_results("3dpw", metric, model_type, save_root_dir)
        metric.on_predict_epoch_end()

    elif eval_dataset == "emdb1" or eval_dataset == "emdb2":
        dataset = EmdbSmplFullSeqDataset(split=1 if eval_dataset=="emdb1" else 2)
        metric = EMDBMetricMocap(emdb_split=1 if eval_dataset=="emdb1" else 2)

        smplx = make_smplx("supermotion")
        smpl = {"male": make_smplx("smpl", gender="male"), "female": make_smplx("smpl", gender="female")}
        J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
        smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt")
        faces_smpl = smpl["male"].faces
        faces_smplx = smplx.faces
        loaded_metrics, done_vids = _load_progress(eval_dataset, model_type, save_root_dir)
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming {eval_dataset} evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx_emdb(batch)
            batch["masks_path"] = [path.replace("images", "masks").replace(".jpg", ".png") for path in batch["images_path"]]
            pred = pl_model.predict(batch, return_human_world_points=True)
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress(eval_dataset, metric.metric_aggregator, model_type, save_root_dir)
            _save_eval_results(eval_dataset, metric, model_type, save_root_dir)

        _save_eval_results(eval_dataset, metric, model_type, save_root_dir)
        metric.on_predict_epoch_end()
    
    elif eval_dataset == "rich":
        dataset = RichSmplFullSeqDataset()
        metric = RichMetricMocap()

        # SMPL
        smplx_model = {
            "male": make_smplx("rich-smplx", gender="male"),
            "female": make_smplx("rich-smplx", gender="female"),
            "neutral": make_smplx("rich-smplx", gender="neutral"),
        }
        J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
        smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt")
        faces_smpl = make_smplx("smpl").faces
        faces_smplx = smplx_model["neutral"].faces
        loaded_metrics, done_vids = _load_progress("rich", model_type, save_root_dir)
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming rich evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx_RICH(batch)
            pred = pl_model.predict(batch)
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress("rich", metric.metric_aggregator, model_type, save_root_dir)
            _save_eval_results("rich", metric, model_type, save_root_dir)

        _save_eval_results("rich", metric, model_type, save_root_dir)
        metric.on_predict_epoch_end()


# python gvhmr_tools/train_vggt.py global/task=gvhmr/test_3dpw exp=gvhmr/mixed/mixed
