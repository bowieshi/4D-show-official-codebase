# import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks.checkpoint import Checkpoint
import sys
import torch
sys.path.append("/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR")  # Add parent directory to sys.path
from hmr4d.utils.pylogger import Log
from hmr4d.configs import register_store_gvhmr
from hmr4d.utils.vis.rich_logger import print_cfg
from hmr4d.utils.net_utils import load_pretrained_model, get_resume_ckpt_path

from inference.inference import inference_sequence
from inference.inference_util import load_model

class VGGTLightningWrapper(pl.LightningModule):

    def __init__(self, model):
        super().__init__()

        # instantiate your original model
        self.model = model
        self.test_step = self.predict_step = self.validation_step

        # evaluation only, no optimizer needed
        self.save_hyperparameters()

    @torch.no_grad()
    def predict(self, data, static_cam=False):
        """auto add batch dim
        data: {
            "length": int, or Torch.Tensor,
            "kp2d": (F, 3)
            "bbx_xys": (F, 3)
            "K_fullimg": (F, 3, 3)
            "cam_angvel": (F, 3)
            "images_path": (F, )
        }

        """
        batch = {
            "length": data["length"][None],
            "bbx_xys": data["bbx_xys"][None],
            "K_fullimg": data["K_fullimg"][None],
            "cam_angvel": data["cam_angvel"][None],
            "images_path": [data["images_path"]],
        }
        pred = inference_sequence(self.model, batch)
        return pred
    
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        return self.predict(batch)


    # def validation_step(self, batch, batch_idx, dataloader_idx=0):
    #     # Options & Check
    #     do_postproc = self.trainer.state.stage == "test"  # Only apply postproc in test
    #     do_flip_test = "flip_test" in batch
    #     do_postproc_not_flip_test = do_postproc and not do_flip_test  # later pp when flip_test
    #     assert batch["B"] == 1, "Only support batch size 1 in evalution."

    #     # ROPE inference
    #     obs = normalize_kp2d(batch["kp2d"], batch["bbx_xys"])
    #     if "mask" in batch:
    #         obs[0, ~batch["mask"][0]] = 0

    #     batch_ = {
    #         "length": batch["length"],
    #         "obs": obs,
    #         "bbx_xys": batch["bbx_xys"],
    #         "K_fullimg": batch["K_fullimg"],
    #         "cam_angvel": batch["cam_angvel"],
    #         "f_imgseq": batch["f_imgseq"],
    #     }
    #     outputs = self.pipeline.forward(batch_, train=False, postproc=do_postproc_not_flip_test)
    #     outputs["pred_smpl_params_global"] = {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()}
    #     outputs["pred_smpl_params_incam"] = {k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()}

    #     if do_flip_test:
    #         flip_test = batch["flip_test"]
    #         obs = normalize_kp2d(flip_test["kp2d"], flip_test["bbx_xys"])
    #         if "mask" in batch:
    #             obs[0, ~batch["mask"][0]] = 0

    #         batch_ = {
    #             "length": batch["length"],
    #             "obs": obs,
    #             "bbx_xys": flip_test["bbx_xys"],
    #             "K_fullimg": batch["K_fullimg"],
    #             "cam_angvel": flip_test["cam_angvel"],
    #             "f_imgseq": flip_test["f_imgseq"],
    #         }
    #         flipped_outputs = self.pipeline.forward(batch_, train=False)

    #         # First update incam results
    #         flipped_outputs["pred_smpl_params_incam"] = {
    #             k: v[0] for k, v in flipped_outputs["pred_smpl_params_incam"].items()
    #         }
    #         smpl_params1 = outputs["pred_smpl_params_incam"]
    #         smpl_params2 = flip_smplx_params(flipped_outputs["pred_smpl_params_incam"])

    #         smpl_params_avg = smpl_params1.copy()
    #         smpl_params_avg["betas"] = (smpl_params1["betas"] + smpl_params2["betas"]) / 2
    #         smpl_params_avg["body_pose"] = avg_smplx_aa(smpl_params1["body_pose"], smpl_params2["body_pose"])
    #         smpl_params_avg["global_orient"] = avg_smplx_aa(
    #             smpl_params1["global_orient"], smpl_params2["global_orient"]
    #         )
    #         outputs["pred_smpl_params_incam"] = smpl_params_avg

    #         # Then update global results
    #         outputs["pred_smpl_params_global"]["betas"] = smpl_params_avg["betas"]
    #         outputs["pred_smpl_params_global"]["body_pose"] = smpl_params_avg["body_pose"]

    #         # Finally, apply postprocess
    #         if do_postproc:
    #             # temporarily recover the original batch-dim
    #             outputs["pred_smpl_params_global"] = {k: v[None] for k, v in outputs["pred_smpl_params_global"].items()}
    #             outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(outputs, self.pipeline.endecoder)
    #             body_pose = process_ik(outputs, self.pipeline.endecoder)
    #             outputs["pred_smpl_params_global"] = {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()}

    #             outputs["pred_smpl_params_global"]["body_pose"] = body_pose[0]
    #             # outputs["pred_smpl_params_incam"]["body_pose"] = body_pose[0]

    #     return outputs


def get_callbacks(cfg: DictConfig) -> list:
    """Parse and instantiate all the callbacks in the config."""
    if not hasattr(cfg, "callbacks") or cfg.callbacks is None:
        return None
    # Handle special callbacks
    enable_checkpointing = cfg.pl_trainer.get("enable_checkpointing", True)
    # Instantiate all the callbacks
    callbacks = []
    for callback in cfg.callbacks.values():
        if callback is not None:
            cb = hydra.utils.instantiate(callback, _recursive_=False)
            # skip when disable checkpointing and the callback is Checkpoint
            if not enable_checkpointing and isinstance(cb, Checkpoint):
                continue
            else:
                callbacks.append(cb)
    return callbacks


def train(cfg: DictConfig) -> None:
    """Train/Test"""
    Log.info(f"[Exp Name]: {cfg.exp_name}")
    if cfg.task == "fit":
        Log.info(f"[GPU x Batch] = {cfg.pl_trainer.devices} x {cfg.data.loader_opts.train.batch_size}")
    pl.seed_everything(cfg.seed)

    # preparation
    datamodule: pl.LightningDataModule = hydra.utils.instantiate(cfg.data, _recursive_=False)
    # model: pl.LightningModule = hydra.utils.instantiate(cfg.model, _recursive_=False)

    model_cfg_path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/config/default.yaml"
    model_cfg = OmegaConf.load(model_cfg_path)
    path = "/vast/projects/lingjie6/egocentric-video-model/boaoshi/VGGT-HMR/training/logs/exp_29_train_smplx_decoder/ckpts/checkpoint_30.pt"
    model = load_model(path, model_cfg.model.cfg)
    pl_model = VGGTLightningWrapper(model)
    # if cfg.ckpt_path is not None:
    #     load_pretrained_model(model, cfg.ckpt_path)

    # PL callbacks and logger
    callbacks = get_callbacks(cfg)
    has_ckpt_cb = any([isinstance(cb, Checkpoint) for cb in callbacks])
    if not has_ckpt_cb and cfg.pl_trainer.get("enable_checkpointing", True):
        Log.warning("No checkpoint-callback found. Disabling PL auto checkpointing.")
        cfg.pl_trainer = {**cfg.pl_trainer, "enable_checkpointing": False}
    logger = hydra.utils.instantiate(cfg.logger, _recursive_=False)

    # PL-Trainer
    if cfg.task == "test":
        Log.info("Test mode forces full-precision.")
        cfg.pl_trainer = {**cfg.pl_trainer, "precision": 32}
    trainer = pl.Trainer(
        accelerator="gpu",
        logger=logger if logger is not None else False,
        callbacks=callbacks,
        **cfg.pl_trainer,
    )

    if cfg.task == "fit":
        resume_path = None
        if cfg.resume_mode is not None:
            resume_path = get_resume_ckpt_path(cfg.resume_mode, ckpt_dir=cfg.callbacks.model_checkpoint.dirpath)
            Log.info(f"Resume training from {resume_path}")
        Log.info("Start Fitiing...")
        trainer.fit(pl_model, datamodule.train_dataloader(), datamodule.val_dataloader(), ckpt_path=resume_path)
    elif cfg.task == "test":
        Log.info("Start Testing...")
        trainer.test(pl_model, datamodule.test_dataloader())
    else:
        raise ValueError(f"Unknown task: {cfg.task}")

    Log.info("End of script.")


@hydra.main(version_base="1.3", config_path="../hmr4d/configs", config_name="train")
def main(cfg) -> None:
    print_cfg(cfg, use_rich=True)
    train(cfg)

from hydra.core.global_hydra import GlobalHydra
if __name__ == "__main__":
    register_store_gvhmr()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    main()

# python gvhmr_tools/train_vggt.py global/task=gvhmr/test_3dpw exp=gvhmr/mixed/mixed