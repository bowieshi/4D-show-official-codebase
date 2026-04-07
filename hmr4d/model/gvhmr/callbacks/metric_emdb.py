import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
from hmr4d.configs import MainStore, builds

from hmr4d.utils.comm.gather import all_gather
from hmr4d.utils.pylogger import Log

from hmr4d.utils.eval.eval_utils import (
    compute_camcoord_metrics,
    compute_camcoord_human_scene_synchronize_metrics, 
    compute_global_metrics,
    compute_camcoord_perjoint_metrics,
    first_align_joints,
    global_align_joints,
    align_pcl,
    rearrange_by_mask,
    as_np_array,
)
from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
from hmr4d.utils.smplx_utils import make_smplx
from einops import einsum, rearrange

from hmr4d.utils.wis3d_utils import make_wis3d, add_motion_as_lines
from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static
from hmr4d.utils.geo.hmr_cam import estimate_focal_length
from hmr4d.utils.video_io_utils import read_video_np, save_video
import imageio
from tqdm import tqdm
from pathlib import Path
import numpy as np
import cv2


class EMDBMetricMocap(pl.Callback):
    def __init__(self, emdb_split=1):
        """
        Args:
            emdb_split: 1 to evaluate incam, 2 to evaluate global
        """
        super().__init__()
        # vid->result
        if emdb_split == 1:
            self.target_dataset_id = "EMDB_1"
            self.metric_aggregator = {
                "pa_mpjpe": {},
                "mpjpe": {},
                "pve": {},
                "accel": {},
                "chamfer_abs_p0_100": {},
                "chamfer_norm_pct_p0_100": {},
                "xy_scale_mse_p0_100": {},
                "chamfer_abs_p5_95": {},
                "chamfer_norm_pct_p5_95": {},
                "xy_scale_mse_p5_95": {},
                "chamfer_abs_p10_90": {},
                "chamfer_norm_pct_p10_90": {},
                "xy_scale_mse_p10_90": {},
            }
        elif emdb_split == 2:
            self.target_dataset_id = "EMDB_2"
            self.metric_aggregator = {
                "wa2_mpjpe": {},
                "waa_mpjpe": {},
                "rte": {},
                "jitter": {},
                "fs": {},
                "chamfer": {},
            }
        else:
            raise ValueError(f"Unknown emdb_split: {emdb_split}")

        # SMPL
        self.smplx = make_smplx("supermotion")
        self.smpl_model = {"male": make_smplx("smpl", gender="male"), "female": make_smplx("smpl", gender="female")}

        self.J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
        self.smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt")
        self.faces_smpl = self.smpl_model["male"].faces
        self.faces_smplx = self.smplx.faces

        # The metrics are calculated similarly for val/test/predict
        self.on_test_batch_end = self.on_validation_batch_end = self.on_predict_batch_end

        # Only validation record the metrics with logger
        self.on_test_epoch_end = self.on_validation_epoch_end = self.on_predict_epoch_end

    def _save_emdb2_root_traj_debug_plot(self, vid, pred_j3d_glob, target_j3d_glob, mask=None):
        """Save a 2D (XZ plane) root-trajectory debug plot for EMDB2 global metrics."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            Log.warning(f"Skip EMDB2 root trajectory plot for {vid}: matplotlib unavailable ({e}).")
            return

        pred_j3d_glob = pred_j3d_glob.detach().cpu()
        target_j3d_glob = target_j3d_glob.detach().cpu()
        if mask is not None:
            mask = mask.detach().cpu().bool()
            pred_j3d_glob = pred_j3d_glob[mask].clone()
            target_j3d_glob = target_j3d_glob[mask].clone()

        if pred_j3d_glob.numel() == 0 or target_j3d_glob.numel() == 0:
            Log.warning(f"Skip EMDB2 root trajectory plot for {vid}: empty trajectory.")
            return

        pred_first_aligned = first_align_joints(target_j3d_glob, pred_j3d_glob)
        pred_global_aligned = global_align_joints(target_j3d_glob, pred_j3d_glob)

        target_root = target_j3d_glob[:, 0]
        pred_root = pred_j3d_glob[:, 0]
        _, rte_rot, rte_trans = align_pcl(target_root[None, :], pred_root[None, :], fixed_scale=True)
        pred_root_rte_aligned = (
            torch.einsum("tij,tnj->tni", rte_rot, pred_root[None, :]) + rte_trans[:, None]
        )[0]

        target_xz = target_root[:, [0, 2]].numpy()
        pred_raw_xz = pred_root[:, [0, 2]].numpy()
        pred_first_xz = pred_first_aligned[:, 0, [0, 2]].numpy()
        pred_global_xz = pred_global_aligned[:, 0, [0, 2]].numpy()
        pred_rte_xz = pred_root_rte_aligned[:, [0, 2]].numpy()

        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        panels = [
            ("Raw trajectory", pred_raw_xz),
            ("First-2-frame aligned (WA2)", pred_first_xz),
            ("Global aligned (WAA)", pred_global_xz),
            ("RTE alignment (fixed-scale)", pred_rte_xz),
        ]

        for ax, (title, pred_xz) in zip(axes.reshape(-1), panels):
            ax.plot(target_xz[:, 0], target_xz[:, 1], color="tab:green", linewidth=2.0, label="GT root")
            ax.plot(pred_xz[:, 0], pred_xz[:, 1], color="tab:blue", linewidth=1.8, label="Pred root")
            ax.scatter(target_xz[0, 0], target_xz[0, 1], color="tab:green", s=18)
            ax.scatter(pred_xz[0, 0], pred_xz[0, 1], color="tab:blue", s=18)
            ax.set_title(title)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Z (m)")
            ax.grid(True, alpha=0.25)
            ax.axis("equal")

        axes[0, 0].legend(loc="best")
        fig.suptitle(f"EMDB2 root trajectory debug: {vid}")

        out_dir = Path("eval_results")
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_vid = str(vid).replace("/", "_").replace("\\", "_").replace(" ", "_")
        out_path = out_dir / f"{safe_vid}_root_traj_debug.png"
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        Log.info(f"Saved EMDB2 root trajectory debug plot: {out_path}")

    # ================== Batch-based Computation  ================== #
    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """The behaviour is the same for val/test/predict"""
        assert batch["B"] == 1
        dataset_id = batch["meta"]["dataset_id"]
        if dataset_id != self.target_dataset_id:
            return

        # Move to cuda if not
        self.smplx = self.smplx.cuda()
        for g in ["male", "female"]:
            self.smpl_model[g] = self.smpl_model[g].cuda()
        self.J_regressor = self.J_regressor.cuda()
        self.smplx2smpl = self.smplx2smpl.cuda()

        vid = batch["meta"]["vid"]
        # seq_length = batch["length"].item()
        gender = batch["gender"]
        T_w2c = batch["T_w2c"].cuda()
        mask = batch["mask"].cuda()

        # Groundtruth (world, cam)
        target_w_params = {k: v.cuda() for k, v in batch["smpl_params"].items()}
        target_w_output = self.smpl_model[gender](**target_w_params)
        target_w_verts = target_w_output.vertices
        target_w_j3d = torch.matmul(self.J_regressor, target_w_verts)
        target_c_verts = apply_T_on_points(target_w_verts, T_w2c)
        target_c_j3d = apply_T_on_points(target_w_j3d, T_w2c)

        # + Prediction -> Metric
        if self.target_dataset_id == "EMDB_1":  # in camera metrics
            # 1. cam
            outputs["pred_smpl_params_incam"] = {k: v.cuda() for k, v in outputs["pred_smpl_params_incam"].items()}
            pred_smpl_params_incam = outputs["pred_smpl_params_incam"]
            smpl_out = self.smplx(**pred_smpl_params_incam)
            pred_c_verts = torch.stack([torch.matmul(self.smplx2smpl, v_) for v_ in smpl_out.vertices])
            pred_c_j3d = einsum(self.J_regressor, pred_c_verts, "j v, l v i -> l j i")
            del smpl_out  # Prevent OOM

            batch_eval = {
                "pred_j3d": pred_c_j3d,
                "target_j3d": target_c_j3d,
                "pred_verts": pred_c_verts,
                "target_verts": target_c_verts,
            }
            # save batch_eval as npy for debugging
            # np.save(f"/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/evaluation_tools/eval_results/unish/{vid}_batch_eval.npy", batch_eval)

            camcoord_metrics = compute_camcoord_metrics(batch_eval, mask=mask)
            human_scene_synchronize_metric = compute_camcoord_human_scene_synchronize_metrics(
                batch_eval,
                faces=self.faces_smpl,
                valid_human_points_cam_list=outputs["valid_human_points_cam_list"],
                pred_intrinsics=outputs["pred_intrinsics"],
                human_mask_list=outputs["human_masks"], 
                mask=mask,
            )
            for k in camcoord_metrics:
                self.metric_aggregator[k][vid] = as_np_array(camcoord_metrics[k])
                print("[Seq Metric] ", k, camcoord_metrics[k].mean().item(), " for ", vid)
            for metric_key, metric_value in human_scene_synchronize_metric.items():
                if metric_key in self.metric_aggregator:
                    self.metric_aggregator[metric_key][vid] = as_np_array(metric_value)
                    print("[Seq Metric] ", metric_key, metric_value.mean().item(), " for ", vid)

        elif self.target_dataset_id == "EMDB_2":  # global metrics
            # 2. global (align-y axis)
            outputs["pred_smpl_params_global"] = {k: v.cuda() for k, v in outputs["pred_smpl_params_global"].items()}
            pred_smpl_params_global = outputs["pred_smpl_params_global"]
            smpl_out = self.smplx(**pred_smpl_params_global)
            pred_ay_verts = torch.stack([torch.matmul(self.smplx2smpl, v_) for v_ in smpl_out.vertices])
            pred_ay_j3d = einsum(self.J_regressor, pred_ay_verts, "j v, l v i -> l j i")
            del smpl_out  # Prevent OOM

            batch_eval = {
                "pred_j3d_glob": pred_ay_j3d,
                "target_j3d_glob": target_w_j3d,
                "pred_verts_glob": pred_ay_verts,
                "target_verts_glob": target_w_verts,
            }
            global_metrics = compute_global_metrics(batch_eval, mask=mask)
            self._save_emdb2_root_traj_debug_plot(
                vid=vid,
                pred_j3d_glob=pred_ay_j3d,
                target_j3d_glob=target_w_j3d,
                mask=mask,
            )
            for k in global_metrics:
                self.metric_aggregator[k][vid] = as_np_array(global_metrics[k])
                print("[Seq Metric] ", k, global_metrics[k].mean().item(), " for ", vid)

        if False:  # wis3d debug
            wis3d = make_wis3d(name="debug-emdb-incam")
            pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, [0]]  # (L, J, 3)
            target_cr_j3d = target_c_j3d - target_c_j3d[:, [0]]  # (L, J, 3)
            add_motion_as_lines(pred_cr_j3d, wis3d, name="pred_cr_j3d", const_color="blue")
            add_motion_as_lines(target_cr_j3d, wis3d, name="target_cr_j3d", const_color="green")

        if False:  # Dump wis3d
            vid = batch["meta"][0]["vid"]
            split = batch["meta_render"][0]["split"]
            wis3d = make_wis3d(name=f"dump_emdb{split}-{vid}")
            R_cam_type = batch["meta_render"][0]["R_cam_type"]

            pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, [0]]  # (L, J, 3)
            target_cr_j3d = target_c_j3d - target_c_j3d[:, [0]]  # (L, J, 3)
            add_motion_as_lines(pred_cr_j3d, wis3d, name="pred_cr_j3d", const_color="blue")
            add_motion_as_lines(target_cr_j3d, wis3d, name="target_cr_j3d", const_color="green")
            add_motion_as_lines(pred_ay_j3d, wis3d, name=f"pred_ay_j3d@{R_cam_type}")
            # add_motion_as_lines(target_w_j3d, wis3d, name="target_ay_j3d")

        if False:  # Render incam
            # -- rendering code -- #
            vname = batch["meta_render"][0]["name"]
            video_path = batch["meta_render"][0]["video_path"]
            width, height = batch["meta_render"][0]["width_height"]
            K = batch["meta_render"][0]["K"]
            faces = self.faces_smpl
            split = batch["meta_render"][0]["split"]

            out_fn = f"outputs/dump_render_emdb{split}/{vname}.mp4"
            Path(out_fn).parent.mkdir(exist_ok=True, parents=True)

            # renderer
            renderer = Renderer(width, height, device="cuda", faces=faces, K=K)
            # not skipping invalid frames
            resize_factor = 0.25
            images = read_video_np(video_path, scale=resize_factor)  # (F, H, W, 3), uint8, numpy
            frame_id = batch["meta_render"][0]["frame_id"]
            bbx_xys_render = batch["meta_render"][0]["bbx_xys"]
            metric_vis = rearrange_by_mask(torch.from_numpy(self.metric_aggregator["mpjpe"][vid]), mask)

            # -- render mesh -- #
            verts_incam = pred_c_verts
            output_images = []
            for i in tqdm(range(len(images)), desc=f"Rendering {vname}"):
                img = renderer.render_mesh(verts_incam[i].cuda(), images[i], [0.8, 0.8, 0.8])
                # bbx
                bbx_xys_ = bbx_xys_render[i].cpu().numpy()
                lu_point = (bbx_xys_[:2] - bbx_xys_[2:] / 2).astype(int)
                rd_point = (bbx_xys_[:2] + bbx_xys_[2:] / 2).astype(int)
                img = cv2.rectangle(img, lu_point, rd_point, (255, 178, 102), 2)

                if metric_vis[i] > 0:
                    text = f"pred mpjpe: {metric_vis[i]:.1f}"
                    text_color = (244, 10, 20) if metric_vis[i] > 80 else (0, 205, 0)  # red or green
                    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_color, 2)

                output_images.append(img)
            save_video(output_images, out_fn, quality=5)

        if False:  # Visualize incam + global results

            def move_to_start_point_face_z(verts):
                "XZ to origin, Start from the ground, Face-Z"
                verts = verts.clone()  # (L, V, 3)
                xz_mean = verts[0].mean(0)[[0, 2]]
                y_min = verts[0, :, [1]].min()
                offset = torch.tensor([[[xz_mean[0], y_min, xz_mean[1]]]]).to(verts)
                verts = verts - offset

                T_ay2ayfz = compute_T_ayfz2ay(einsum(self.J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
                verts = apply_T_on_points(verts, T_ay2ayfz)
                return verts

            verts_incam = pred_c_verts.clone()
            # verts_glob = move_to_start_point_face_z(target_ay_verts)  # gt
            verts_glob = move_to_start_point_face_z(pred_ay_verts)
            global_R, global_T, global_lights = get_global_cameras_static(verts_glob.cpu())

            # -- rendering code (global version FOV=55) -- #
            vname = batch["meta_render"][0]["name"]
            width, height = batch["meta_render"][0]["width_height"]
            K = batch["meta_render"][0]["K"]
            faces = self.faces_smpl
            out_fn = f"outputs/dump_render_global/{vname}.mp4"
            Path(out_fn).parent.mkdir(exist_ok=True, parents=True)
            writer = imageio.get_writer(out_fn, fps=30, mode="I", format="FFMPEG", macro_block_size=1)

            # two renderers
            renderer_incam = Renderer(width, height, device="cuda", faces=faces, K=K)
            renderer_glob = Renderer(width, height, estimate_focal_length(width, height), device="cuda", faces=faces)

            # imgs
            video_path = batch["meta_render"][0]["video_path"]
            frame_id = batch["meta_render"][0]["frame_id"].cpu().numpy()
            images = read_video_np(video_path, frame_id=frame_id)  # (F, H/4, W/4, 3), uint8, numpy

            # Actual rendering
            cx, cz = (verts_glob.mean(1).max(0)[0] + verts_glob.mean(1).min(0)[0])[[0, 2]] / 2.0
            scale = (verts_glob.mean(1).max(0)[0] - verts_glob.mean(1).min(0)[0])[[0, 2]].max() * 1.5
            renderer_glob.set_ground(scale, cx.item(), cz.item())
            color = torch.ones(3).float().cuda() * 0.8

            for i in tqdm(range(seq_length), desc=f"Rendering {vname}"):
                # incam
                img_overlay_pred = renderer_incam.render_mesh(verts_incam[i].cuda(), images[i], [0.8, 0.8, 0.8])
                if batch["meta_render"][0].get("bbx_xys", None) is not None:  # draw bbox lines
                    bbx_xys = batch["meta_render"][0]["bbx_xys"][i].cpu().numpy()
                    lu_point = (bbx_xys[:2] - bbx_xys[2:] / 2).astype(int)
                    rd_point = (bbx_xys[:2] + bbx_xys[2:] / 2).astype(int)
                    img_overlay_pred = cv2.rectangle(img_overlay_pred, lu_point, rd_point, (255, 178, 102), 2)
                pred_mpjpe_ = self.metric_aggregator["mpjpe"][vid][i]
                text = f"pred mpjpe: {pred_mpjpe_:.1f}"
                cv2.putText(img_overlay_pred, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 100, 200), 2)

                # glob
                cameras = renderer_glob.create_camera(global_R[i], global_T[i])
                img_glob = renderer_glob.render_with_ground(verts_glob[[i]], color[None], cameras, global_lights)

                # write
                img = np.concatenate([img_overlay_pred, img_glob], axis=1)
                writer.append_data(img)
            writer.close()
            pass

    # ================== Epoch Summary  ================== #
    def on_predict_epoch_end(self):
        """Without logger"""
        local_rank, world_size = 0, 1
        if "mpjpe" in self.metric_aggregator:
            monitor_metric = "mpjpe"
        else:
            monitor_metric = list(self.metric_aggregator.keys())[0]

        # Reduce metric_aggregator across all processes
        metric_keys = list(self.metric_aggregator.keys())
        with torch.inference_mode(False):  # allow in-place operation of all_gather
            metric_aggregator_gathered = all_gather(self.metric_aggregator)  # list of dict
        for metric_key in metric_keys:
            for d in metric_aggregator_gathered:
                self.metric_aggregator[metric_key].update(d[metric_key])

        total = len(self.metric_aggregator[monitor_metric])
        Log.info(f"{total} sequences evaluated in {self.__class__.__name__}")
        if total == 0:
            return

        # print monitored metric per sequence
        mm_per_seq = {k: v.mean() for k, v in self.metric_aggregator[monitor_metric].items()}
        if len(mm_per_seq) > 0:
            sorted_mm_per_seq = sorted(mm_per_seq.items(), key=lambda x: x[1], reverse=True)
            n_worst = len(sorted_mm_per_seq)
            # n_worst = 5 if trainer.state.stage == "validate" else len(sorted_mm_per_seq)
            if local_rank == 0:
                Log.info(
                    f"monitored metric {monitor_metric} per sequence\n"
                    + "\n".join([f"{m:5.1f} : {s}" for s, m in sorted_mm_per_seq[:n_worst]])
                    + "\n------"
                )

        # average over all batches
        metrics_avg = {k: np.concatenate(list(v.values())).mean() for k, v in self.metric_aggregator.items()}
        if local_rank == 0:
            Log.info(
                f"[Metrics] {self.target_dataset_id}:\n"
                + "\n".join(f"{k}: {v:.1f}" for k, v in metrics_avg.items())
                + "\n------"
            )

        # save to logger if available
        # if pl_module.logger is not None:
        #     cur_epoch = pl_module.current_epoch
        #     for k, v in metrics_avg.items():
        #         pl_module.logger.log_metrics({f"val_metric_{self.target_dataset_id}/{k}": v}, step=cur_epoch)

        # reset
        for k in self.metric_aggregator:
            self.metric_aggregator[k] = {}


# emdb1_node = builds(MetricMocap, emdb_split=1)
# emdb2_node = builds(MetricMocap, emdb_split=2)
# MainStore.store(name="metric_emdb1", node=emdb1_node, group="callbacks", package="callbacks.metric_emdb1")
# MainStore.store(name="metric_emdb2", node=emdb2_node, group="callbacks", package="callbacks.metric_emdb2")
