import argparse

import hydra
import os
import cv2
import json
from datetime import datetime
from omegaconf import DictConfig, OmegaConf
import sys
import torch
import torch
import numpy as np
sys.path.append("/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR")  # Add parent directory to sys.path

from hmr4d.utils.smplx_utils import make_smplx

from hmr4d.dataset.threedpw.threedpw_motion_test import ThreedpwSmplFullSeqDataset
from hmr4d.dataset.emdb.emdb_motion_test import EmdbSmplFullSeqDataset
from hmr4d.dataset.rich.rich_motion_test import RichSmplFullSeqDataset

from hmr4d.model.gvhmr.callbacks.metric_3dpw import ThreeDPWMetricMocap
from hmr4d.model.gvhmr.callbacks.metric_emdb import EMDBMetricMocap
from hmr4d.model.gvhmr.callbacks.metric_rich import RichMetricMocap

from inference.inference import inference_sequence
from inference.inference_util import load_model, segment_human_with_bbx
from evaluation_tools.sam3_tools import build_sam3_image_processor, inference_single_image_with_bbox

SAM3_MODEL = None

class VGGTLightningWrapper():

    def __init__(self, model, model_type, device="cuda"):
        super().__init__()
        self.device = device
        # instantiate your original model
        self.model = model.to(device)
        self.model_type = model_type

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
        pred = inference_sequence(self.model, batch, chunk_size=30, device=self.device, use_gt_intri=use_gt_intri, fix_cam=static_cam, return_human_world_points=return_human_world_points, model_type=self.model_type)
        return pred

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


def preprocess_bbx(batch, model=None):
    target_w_params = {k: v for k, v in batch["smpl_params"].items()}
    gender = batch["gender"]

    target_w_output = model[gender](**target_w_params)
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
    # # visualization (only part with loop)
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


def segment_human_sam3(batch, vid):
    global SAM3_MODEL

    if SAM3_MODEL is None:
        raise RuntimeError("SAM3_MODEL is not initialized. Please build it before entering evaluation loops.")

    image_paths = batch.get("images_path", [])
    bbx = batch.get("bbx", None)
    masks_path = batch.get("masks_path", None)

    if bbx is None:
        raise ValueError(f"Missing 'bbx' in batch for sequence: {vid}")
    if masks_path is None:
        raise ValueError(f"Missing 'masks_path' in batch for sequence: {vid}")
    if len(image_paths) != len(masks_path):
        raise ValueError(
            f"Length mismatch for sequence {vid}: "
            f"len(images_path)={len(image_paths)} vs len(masks_path)={len(masks_path)}"
        )

    if torch.is_tensor(bbx):
        bbx_iter = bbx.detach().cpu().tolist()
    else:
        bbx_iter = [
            item.detach().cpu().tolist() if torch.is_tensor(item) else list(item)
            for item in bbx
        ]

    if len(bbx_iter) != len(image_paths):
        raise ValueError(
            f"Length mismatch for sequence {vid}: "
            f"len(bbx)={len(bbx_iter)} vs len(images_path)={len(image_paths)}"
        )

    for image_path, bbox_norm_xyxy, mask_path in zip(image_paths, bbx_iter, masks_path):
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        inference_single_image_with_bbox(
            image=image_path,
            bbox=bbox_norm_xyxy,
            model=SAM3_MODEL,
            save_path=mask_path,
        )

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate human motion estimation on 3DPW and EMDB datasets.")
    parser.add_argument("--eval_dataset", type=str, default="3dpw", choices=["3dpw", "emdb1", "emdb2", "rich"], help="Dataset to evaluate on: '3dpw', 'emdb1', 'emdb2', or 'rich'")
    parser.add_argument("--model_cfg_path", type=str, default=None, help="Path to the model config YAML file.")
    parser.add_argument("--model_ckpt_path", type=str, required=True, help="Path to the model checkpoint file.")
    parser.add_argument("--name", type=str, default=None, help="Root directory to save evaluation progress and results. Defaults to 'eval_results' in the current directory.")
    parser.add_argument("--model_type", type=str, default="vggt", help="Type of the model, e.g., 'vggt'.")
    parser.add_argument("--downsample_rate", type=int, default=1, help="Downsample rate for the input sequences. Default is 1 (no downsampling).")
    args = parser.parse_args()

    eval_dataset = args.eval_dataset

    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/default_smplx_decoder.yaml"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo_mask_vggt_feature.yaml"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo.yaml"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_45_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature.yaml"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params.yaml"
    model_cfg_path = args.model_cfg_path
    if model_cfg_path is not None:
        model_cfg = OmegaConf.load(model_cfg_path).model.cfg
    else:
        model_cfg = None
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_29_train_smplx_decoder/ckpts/checkpoint_30.pt"
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo_mask_vggt_feature/ckpts/checkpoint_60.pt"
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo/ckpts/checkpoint_45.pt"
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_45_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature/ckpts/checkpoint_300.pt"
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params/ckpts/checkpoint_355.pt"
    path = args.model_ckpt_path
    model_type = args.model_type
    save_root_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results")
    model = load_model(path, model_cfg, model_type=model_type)
    pl_model = VGGTLightningWrapper(model, model_type=model_type)
    # SAM3_MODEL = build_sam3_image_processor()

    if eval_dataset == "3dpw":
        dataset = ThreedpwSmplFullSeqDataset(downsample_rate=args.downsample_rate)
        metric = ThreeDPWMetricMocap()
        smplx = make_smplx("supermotion_EVAL3DPW")
        smpl = {"male": make_smplx("smpl", gender="male"), "female": make_smplx("smpl", gender="female")}
        J_regressor = torch.load("hmr4d/utils/body_model/smpl_3dpw14_J_regressor_sparse.pt").to_dense()
        J_regressor24 = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
        loaded_metrics, done_vids = _load_progress("3dpw", args.name, save_root_dir)
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming 3dpw evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx(batch, model=smpl)
            batch["masks_path"] = [path.replace("imageFiles", "masks_sam3").replace(vid[:-2], vid).replace(".jpg", ".png") for path in batch["images_path"]]
            # segment_human_sam3(batch, vid)
            # continue
            pred = pl_model.predict(batch, return_human_world_points=True)
            # dict_keys(['smpl_params_global', 'smpl_params_incam', 'K_fullimg', 'extrinsics', 'net_outputs'])
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress("3dpw", metric.metric_aggregator, args.name, save_root_dir)
            _save_eval_results("3dpw", metric, args.name, save_root_dir)

        _save_eval_results("3dpw", metric, args.name, save_root_dir)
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
        loaded_metrics, done_vids = _load_progress(eval_dataset)
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming {eval_dataset} evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx(batch, model=smpl)
            batch["masks_path"] = [path.replace("images", "masks").replace(".jpg", ".png") for path in batch["images_path"]]
            pred = pl_model.predict(batch, return_human_world_points=True)
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress(eval_dataset, metric.metric_aggregator, args.name, save_root_dir)
            _save_eval_results(eval_dataset, metric, args.name, save_root_dir)

        _save_eval_results(eval_dataset, metric, args.name, save_root_dir)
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
        loaded_metrics, done_vids = _load_progress("rich")
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming rich evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx(batch, model=smplx_model)
            pred = pl_model.predict(batch)
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress("rich", metric.metric_aggregator, args.name, save_root_dir)
            _save_eval_results("rich", metric, args.name, save_root_dir)

        _save_eval_results("rich", metric, args.name, save_root_dir)
        metric.on_predict_epoch_end()


# python gvhmr_tools/train_vggt.py global/task=gvhmr/test_3dpw exp=gvhmr/mixed/mixed
# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params/ckpts/checkpoint_355.pt" \
#     --model_type "vggt"

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --model_ckpt_path "checkpoints/unish_release.safetensors" \
#     --model_type "unish"



# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "exp_49_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_direct_mask" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_49_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_direct_mask.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_49_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_direct_mask/ckpts/checkpoint_115.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_46_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_full_params/ckpts/checkpoint_400.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "exp_50_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_temporal_transformer" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_50_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_temporal_transformer.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_50_finetune_smpl_decoder_after_pretrain_with_17_projected_depth_dpt_VGGT_feature_temporal_transformer/ckpts/checkpoint_150.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6








# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "ablation_2_pretrain_vggt_densepose_finetune_decoder" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/ablation_2_pretrain_vggt_densepose_finetune_decoder.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_densepose_finetune_decoder/ckpts/checkpoint_70.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6


# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "ablation_2_pretrain_vggt_raw_finetune_decoder" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/ablation_2_pretrain_vggt_raw_finetune_decoder.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_raw_finetune_decoder/ckpts/checkpoint_60.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "ablation_2_pretrain_vggt_densepose_layer17_finetune_decoder" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/ablation_2_pretrain_vggt_densepose_layer17_finetune_decoder.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_densepose_layer17_finetune_decoder/ckpts/checkpoint_70.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "ablation_2_pretrain_vggt_raw_reverse_finetune_decoder" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/ablation_2_pretrain_vggt_raw_reverse_finetune_decoder.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_raw_reverse_finetune_decoder/ckpts/checkpoint_65.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6

# python evaluation_tools/evaluate.py \
#     --eval_dataset 3dpw \
#     --name "ablation_2_pretrain_vggt_raw_layer23_finetune_decoder" \
#     --model_cfg_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/ablation_2_pretrain_vggt_raw_layer23_finetune_decoder.yaml" \
#     --model_ckpt_path "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_raw_layer23_finetune_decoder/ckpts/checkpoint_60.pt" \
#     --model_type "vggt" \
#     --downsample_rate 6


# python inference/inference.py \
#     --video_path test_imgs/downtown_crossStreets_00 \
#     --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_densepose_layer17_finetune_decoder/ckpts/checkpoint_55.pt \
#     --cfg training/config/ablation_2_pretrain_vggt_densepose_layer17_finetune_decoder.yaml

# python inference/inference.py \
#     --video_path test_imgs/downtown_crossStreets_00 \
#     --checkpoint /vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/ablation_2_pretrain_vggt_densepose_finetune_decoder/ckpts/checkpoint_70.pt \
#     --cfg training/config/ablation_2_pretrain_vggt_densepose_finetune_decoder.yaml