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
from inference.inference_util import load_model

class VGGTLightningWrapper():

    def __init__(self, model, device="cuda"):
        super().__init__()
        self.device = device
        # instantiate your original model
        self.model = model.to(device)

    @torch.no_grad()
    def predict(self, batch, use_gt_intri=False, static_cam=False):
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
        batch["length"] = 30
        batch["kp2d"] = batch["kp2d"][:30]
        batch["bbx"] = batch["bbx"][:30]
        batch["K_fullimg"] = batch["K_fullimg"][:30]
        batch["cam_angvel"] = batch["cam_angvel"][:30]
        batch["images_path"] = batch["images_path"][:30]
        batch["mask"] = batch["mask"][:30]
        print("Batch keys:", batch.keys())
        pred = inference_sequence(self.model, batch, device=self.device, use_gt_intri=use_gt_intri, fix_cam=static_cam)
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


def _eval_results_dir():
    eval_root = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(eval_root, "eval_results")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _progress_path(dataset_name):
    return os.path.join(_eval_results_dir(), f"{dataset_name}_progress.json")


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


def _save_progress(dataset_name, metric_aggregator):
    payload = {
        "dataset": dataset_name,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "metrics_per_seq": _serialize_metric_aggregator(metric_aggregator),
    }
    completed_vids = set()
    for seq_dict in metric_aggregator.values():
        completed_vids.update(seq_dict.keys())
    payload["completed_vids"] = sorted(completed_vids)

    file_path = _progress_path(dataset_name)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved evaluation progress to: {file_path}")


def _load_progress(dataset_name):
    file_path = _progress_path(dataset_name)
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


def _save_eval_results(dataset_name, metric):
    output_dir = _eval_results_dir()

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

if __name__ == "__main__":
    eval_dataset = "emdb1"  # or "emdb"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/default_smplx_decoder.yaml"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo_mask_vggt_feature.yaml"
    # model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo.yaml"
    model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/exp_44_finetune_smpl_decoder_after_pretrain_with_projected_depth_dpt_VGGT_feature.yaml"
    model_cfg = OmegaConf.load(model_cfg_path)
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_29_train_smplx_decoder/ckpts/checkpoint_30.pt"
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo_mask_vggt_feature/ckpts/checkpoint_60.pt"
    # path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_41_smplx_decoder_finetune_under_densepose_pretrain_scannet_tartanair_weighted_cross_attn_only_geo/ckpts/checkpoint_45.pt"
    path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_44_finetune_smpl_decoder_after_pretrain_with_projected_depth_dpt_VGGT_feature/ckpts/checkpoint_155.pt"
    model = load_model(path, model_cfg.model.cfg)
    pl_model = VGGTLightningWrapper(model)
    
    if eval_dataset == "3dpw":
        dataset = ThreedpwSmplFullSeqDataset()
        metric = ThreeDPWMetricMocap()
        smplx = make_smplx("supermotion_EVAL3DPW")
        smpl = {"male": make_smplx("smpl", gender="male"), "female": make_smplx("smpl", gender="female")}
        J_regressor = torch.load("hmr4d/utils/body_model/smpl_3dpw14_J_regressor_sparse.pt").to_dense()
        J_regressor24 = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
        loaded_metrics, done_vids = _load_progress("3dpw")
        _apply_loaded_metrics(metric.metric_aggregator, loaded_metrics)
        if done_vids:
            print(f"Resuming 3dpw evaluation. Already completed: {len(done_vids)} sequences.")

        for idx, batch in enumerate(dataset):
            vid = batch["meta"]["vid"]
            if vid in done_vids:
                print(f"Skipping already-evaluated sequence: {vid}")
                continue
            batch = preprocess_bbx_3dpw(batch)
            pred = pl_model.predict(batch)
            # dict_keys(['smpl_params_global', 'smpl_params_incam', 'K_fullimg', 'extrinsics', 'net_outputs'])
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress("3dpw", metric.metric_aggregator)
            _save_eval_results("3dpw", metric)

        _save_eval_results("3dpw", metric)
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
            batch = preprocess_bbx_emdb(batch)
            pred = pl_model.predict(batch)
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress(eval_dataset, metric.metric_aggregator)
            _save_eval_results(eval_dataset, metric)

        _save_eval_results(eval_dataset, metric)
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
            batch = preprocess_bbx_RICH(batch)
            pred = pl_model.predict(batch)
            batch["B"] = 1
            metric.on_predict_batch_end(None, None, pred["net_outputs"], batch, idx)
            done_vids.add(vid)
            _save_progress("rich", metric.metric_aggregator)
            _save_eval_results("rich", metric)

        _save_eval_results("rich", metric)
        metric.on_predict_epoch_end()


# python gvhmr_tools/train_vggt.py global/task=gvhmr/test_3dpw exp=gvhmr/mixed/mixed
