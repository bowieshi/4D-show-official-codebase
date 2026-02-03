import torch
import torch.nn as nn

from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead

from .aggregator import Aggregator
from .decoder import Decoder

import os
import cv2


def freeze_all_params(modules):
    for module in modules:
        try:
            for n, param in module.named_parameters():
                param.requires_grad = False
        except AttributeError:
            # module is directly a parameter
            module.requires_grad = False


class VDPM(nn.Module):
    def __init__(self, cfg, img_size=518, patch_size=14, embed_dim=1024):
        super().__init__()
        self.cfg = cfg

        self.aggregator = Aggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
        )
        self.decoder = Decoder(
            cfg,
            dim_in=2*embed_dim,
            embed_dim=embed_dim,
            depth=cfg.decoder_depth
        )
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.densepose_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1") if cfg.enable_densepose else None

        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.set_freeze()

    def set_freeze(self):
        to_be_frozen = [self.aggregator.patch_embed]
        freeze_all_params(to_be_frozen)

    # def forward(
    #     self,
    #     batch, autocast_dpt=None
    # ):
    #     images = batch["images"]
    #     # [B, S, 3, H, W]
    #     aggregated_tokens_list, patch_start_idx = self.aggregator(images)

    #     S = images.shape[1]
    #     ones = torch.ones(1, S, dtype=torch.int64)

    #     if autocast_dpt is None:
    #         autocast_dpt = torch.amp.autocast("cuda", enabled=False)
    #     pointmaps = []
    #     with autocast_dpt:
    #         for time_ in range(S):
    #             cond_view_idxs = ones * time_

    #             decoded_tokens = self.decoder(images, aggregated_tokens_list, patch_start_idx, cond_view_idxs)
    #             padded_decoded_tokens = [None] * len(aggregated_tokens_list)
    #             for idx, layer_idx in enumerate(self.point_head.intermediate_layer_idx):
    #                 padded_decoded_tokens[layer_idx] = decoded_tokens[idx]

    #             pts3d, pts3d_conf = self.point_head(
    #                 padded_decoded_tokens, images, patch_start_idx
    #             )

    #             pointmaps.append(dict(
    #                 pts3d=pts3d,
    #                 conf=pts3d_conf
    #             ))
    #     pose_enc_list = self.camera_head(aggregated_tokens_list)

    #     return pose_enc_list, pointmaps

    def forward(
        self,
        batch,
        images=None
    ):
        autocast_amp = torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)

        if images is None:
            images = batch["images"]
        # images: [10, 4, 3, 518, 518]
        
        with autocast_amp:
            aggregated_tokens_list, patch_start_idx = self.aggregator(images)
        B, S = images.shape[:2]

        predictions = dict()
        pointmaps_invariant = []
        pointmaps_invariant_conf = []

        pointmaps_variant, pointmaps_variant_conf = self.point_head(
            aggregated_tokens_list, images, patch_start_idx
        )

        # aggregated_tokens_list:  24 torch.Size([10, 4, 1375, 2048])
        # patch_start_idx:  6
        # pointmaps_variant:  torch.Size([10, 4, 518, 518, 3])
        # pointmaps_variant_conf:  torch.Size([10, 4, 518, 518])

        densepose_list = []
        densepose_conf_list = []
        ones = torch.ones(B, S, dtype=torch.int64)
        for time_ in range(S):
            cond_view_idxs = ones * time_

            with autocast_amp:
                decoded_tokens = self.decoder(images, aggregated_tokens_list, patch_start_idx, cond_view_idxs)
            padded_decoded_tokens = [None] * len(aggregated_tokens_list)
            for idx, layer_idx in enumerate(self.point_head.intermediate_layer_idx):
                padded_decoded_tokens[layer_idx] = decoded_tokens[idx]

            pts3d, pts3d_conf = self.point_head(
                padded_decoded_tokens, images, patch_start_idx
            )


            if self.densepose_head is not None:
                densepose, densepose_conf = self.densepose_head(
                    padded_decoded_tokens, images, patch_start_idx
                )
                densepose_list.append(densepose)
                densepose_conf_list.append(densepose_conf)
            
            pointmaps_invariant.append(pts3d)
            pointmaps_invariant_conf.append(pts3d_conf)

        pose_enc_list = self.camera_head(aggregated_tokens_list)
        predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
        predictions["pose_enc_list"] = pose_enc_list
        predictions["pointmaps_variant"] = pointmaps_variant
        predictions["pointmaps_variant_conf"] = pointmaps_variant_conf
        predictions["pointmaps_invariant"] = pointmaps_invariant
        predictions["pointmaps_invariant_conf"] = pointmaps_invariant_conf
        if self.densepose_head is not None:
            predictions["densepose_list"] = densepose_list
            predictions["densepose_conf_list"] = densepose_conf_list

        return predictions

    def load_state_dict(self, ckpt, is_VGGT_static=False, **kw):
        # don't load these VGGT heads as not needed
        exclude = ["depth_head", "track_head"]
        ckpt = {k:v for k, v in ckpt.items() if k.split('.')[0] not in exclude}
        return super().load_state_dict(ckpt, **kw)
