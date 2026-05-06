import torch
import torch.nn as nn
import torch.nn.functional as F

from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.layers.rope import PositionGetter
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from .aggregator import Aggregator
from .decoder import Decoder
from ..phmr.prompt_encoder import PromptEncoder
from ..phmr.smpl_decoder_phmr import SMPLDecoder
from ..phmr.twoway_transformer_phmr import TwoWayTransformer
from ..phmr.image_encoder import ImageEncoder
from trellis.models.sparse_structure_flow import ModulatedMultiViewCond

import os
import cv2
import random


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
        if self.cfg.enable_invariant_pointmap:
            self.decoder = Decoder(
                cfg,
                dim_in=2*embed_dim,
                embed_dim=embed_dim,
                depth=cfg.decoder_depth
            )
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.densepose_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1") if cfg.enable_densepose else None
        
        self.camera_head = CameraHead(dim_in=2 * embed_dim)

        # embed_dim: int,
        self.enable_smplx = cfg.enable_smplx
        if self.enable_smplx:
            backbone = cfg.smplx_cfg.BACKBONE
            image_size = cfg.smplx_cfg.IMG_SIZE
            image_embedding_size = cfg.smplx_cfg.IMG_SIZE // cfg.smplx_cfg.PATCH_SIZE
            prompt_embed_dim = cfg.smplx_cfg.EMBED_DIM
            decoder_depth = cfg.smplx_cfg.DECODER_DEPTH
            regressor_depth = cfg.smplx_cfg.REGRESSOR_DEPTH
            mlp_dim = cfg.smplx_cfg.MLP_DIM
            inverse_depth = cfg.smplx_cfg.INVERSE_DEPTH
            decoder_attention = cfg.smplx_cfg.TRANSFORMER
            mask_prompt = cfg.smplx_cfg.MASK_PROMPT
            prompt_type = cfg.smplx_cfg.PROMPT_TYPE
            # phmr_encoder_pretrained_path = cfg.smplx_cfg.PHMR_PRETRAINED_CKPT_PATH
            
            self.prompt_encoder = PromptEncoder(
                embed_dim=prompt_embed_dim,
                input_image_size=(image_size, image_size),
                image_embedding_size=(image_embedding_size, image_embedding_size),
                mask_prompt=mask_prompt
            ) if cfg.enable_smplx else None

            # SMPL Decoder
            transformer=TwoWayTransformer(
                depth=decoder_depth,
                embedding_dim=prompt_embed_dim,
                mlp_dim=mlp_dim,
                num_heads=8,
                attention_block=decoder_attention
            ) if cfg.enable_smplx else None
            self.smpl_decoder = SMPLDecoder(
                transformer=transformer,
                transformer_dim=prompt_embed_dim,
                smpl_head_hidden_dim=prompt_embed_dim,
                smpl_head_depth=regressor_depth,
                inverse_depth=inverse_depth,
            ) if cfg.enable_smplx else None
            
            self.image_encoder = ImageEncoder(backbone, prompt_embed_dim) if cfg.smplx_cfg.enable_phmr_encoder else None

            # channels: 1024
            # ctx_channels: 3072
            # num_heads: 16
            # mlp_ratio: 4
            # attn_mode: full
            # use_checkpoint: False
            # use_rope: False
            # share_mod: False
            # qk_rms_norm: True
            # qk_rms_norm_cross: False
            # use_fp16: True
            
            # self.multi_view_cond_encoder = ModulatedMultiViewCond(
            #     channels=cfg.vggt_cond_cfg.channels,
            #     ctx_channels=cfg.vggt_cond_cfg.ctx_channels,
            #     num_heads=cfg.vggt_cond_cfg.num_heads,
            #     mlp_ratio=cfg.vggt_cond_cfg.mlp_ratio,
            #     attn_mode=cfg.vggt_cond_cfg.attn_mode,
            #     use_checkpoint=cfg.vggt_cond_cfg.use_checkpoint,
            #     use_rope=cfg.vggt_cond_cfg.use_rope,
            #     qk_rms_norm=cfg.vggt_cond_cfg.qk_rms_norm,
            #     qk_rms_norm_cross=cfg.vggt_cond_cfg.qk_rms_norm_cross,
            #     use_fp16=cfg.vggt_cond_cfg.use_fp16,
            # ) if cfg.enable_smplx else None

        self.set_freeze()

    def set_freeze(self):
        to_be_frozen = [self.aggregator.patch_embed]
        if self.image_encoder is not None:
            to_be_frozen.append(self.image_encoder.backbone)
            to_be_frozen.append(self.image_encoder.neck)
        freeze_all_params(to_be_frozen)
    
    def sample_humans(self, batch):
        # human_mask_list: B * [H, S, H, W]
        # smplx_params_list: B * [H, S, 184]
        B = len(batch["human_mask_list"])
        sampled_masks_list = []
        sampled_idx_list = []
        for i in range(B):
            H, S, res, _ = batch["human_mask_list"][i].shape
            sampled_idx = random.randint(0, H-1)
            sampled_masks_list.append(batch["human_mask_list"][i][sampled_idx])
            sampled_idx_list.append(sampled_idx)
        sampled_masks_list = torch.stack(sampled_masks_list, dim=0)
        sampled_masks_list = sampled_masks_list.float()
        sampled_idx_list = torch.tensor(sampled_idx_list, dtype=torch.int32)
        # sampled_masks_list [B, S, H, W]
        # sampled_idx_list [B]
        return sampled_masks_list, sampled_idx_list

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

        if self.cfg.enable_densepose:
            dp_map, dp_map_conf = self.densepose_head(
                aggregated_tokens_list, images, patch_start_idx
            )
            predictions["densepose_maps_variant_list"] = dp_map
            predictions["densepose_maps_conf_variant_list"] = dp_map_conf


        pose_enc_list = self.camera_head(aggregated_tokens_list)
        predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
        predictions["pose_enc_list"] = pose_enc_list
        image_hw = batch['images'].shape[-2:]
        pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pose_enc_list[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)

        if self.cfg.enable_smplx:
            images = batch["images"]
            B, S, C, H, W= images.shape
            images = images.reshape(-1, C, H, W)
            if self.cfg.smplx_cfg.enable_phmr_encoder:
                image_embeddings = self.image_encoder(images) # torch.Size([B*S, 2048, 37, 37])
            else:
                image_embeddings = None

            smplx_params_list = []
            sampled_masks_list, sampled_idx_list = self.sample_humans(batch)
            sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(masks=sampled_masks_list)
            # global_token = self.multi_view_cond_encoder(aggregated_tokens_list, dense_embeddings)
            # dense_embeddings [B, S, dim, patch_H, patch_W]
            # dense_embeddings:  torch.Size([36, 1024, 37, 37])                                                                                                                                       
            # dense_embeddings:  torch.Size([12, 3, 1024, 37, 37])                                                                                                                                    
            # len:  24                                                                                                                                                                                
            # aggregated_tokens_list:  torch.Size([12, 3, 1375, 2048]) 
            # global_token:  torch.Size([12, 4096, 1024])
            # dense_embeddings = dense_embeddings.reshape(-1, dim, patch_H, patch_W)
            # self.position_getter = PositionGetter()
            # pos = self.position_getter(B * S, patch_H, patch_W, device=dense_embeddings.device)
            img_pe = self.prompt_encoder.get_dense_pe(size=dense_prompt_embeddings.shape[-2:])
            smplx_params, scale, geometry_feature = self.smpl_decoder(
                pred_intrinsics.reshape(B*S, 3, 3), 
                aggregated_tokens_list, 
                image_embeddings, 
                img_pe, 
                sparse_prompt_embeddings, 
                dense_prompt_embeddings, 
                crossperson=False,
                num_frames=S,
            )
            smplx_params = smplx_params.reshape(B, S, -1)
            scale = scale.reshape(B, S, -1)
            geometry_feature = geometry_feature.reshape(B, S, -1)
            predictions["smplx_params"] = smplx_params
            predictions["scale"] = scale
            predictions["geometry_feature"] = geometry_feature
            predictions["sampled_idx_list"] = sampled_idx_list

        aggregated_tokens_list_dpt = aggregated_tokens_list
        if self.decoder_enable_mask == True:
            mask = mask.float()
            patch_h, patch_w = images.shape[-2] // self.aggregator.patch_size, images.shape[-1] // self.aggregator.patch_size
            # downsample to patch resolution
            patch_mask = F.interpolate(
                mask.view(B * S, 1, H, W),
                size=(patch_h, patch_w),
                mode="nearest"
            )  # (B*S, 1, patch_h, patch_w)
            patch_mask = patch_mask.view(B, S, -1)
            patch_start_idx = 6
            for layer_idx in self.point_head.intermediate_layer_idx:
                x = aggregated_tokens_list_dpt[layer_idx][:, :, patch_start_idx:] * patch_mask.unsqueeze(-1)
                aggregated_tokens_list_dpt[layer_idx] = torch.cat((aggregated_tokens_list_dpt[layer_idx][:, :, :patch_start_idx], x), dim=2)
        pointmaps_variant, pointmaps_variant_conf = self.point_head(
            aggregated_tokens_list_dpt, images, patch_start_idx
        )
        predictions["pointmaps_variant"] = pointmaps_variant
        predictions["pointmaps_variant_conf"] = pointmaps_variant_conf
        
        # aggregated_tokens_list:  24 torch.Size([10, 4, 1375, 2048])
        # patch_start_idx:  6
        # pointmaps_variant:  torch.Size([10, 4, 518, 518, 3])
        # pointmaps_variant_conf:  torch.Size([10, 4, 518, 518])
        if self.cfg.enable_invariant_pointmap:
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
                    dp_map, dp_map_conf = self.densepose_head(
                        padded_decoded_tokens, images, patch_start_idx
                    )
                    predictions.setdefault("densepose_maps_list", []).append(dp_map)
                    predictions.setdefault("densepose_maps_conf_list", []).append(dp_map_conf)
                
                pointmaps_invariant.append(pts3d)
                pointmaps_invariant_conf.append(pts3d_conf)
                
                if self.enable_smplx:
                    sampled_masks_list, sampled_idx_list = self.sample_humans(batch)
                    _, dense_embeddings = self.prompt_encoder(masks=sampled_masks_list)
                    # dense_embeddings [B, S, dim, patch_H, patch_W]
                    smplx_feature = self.image_encoder(images.reshape(-1, *images.shape[2:])) if self.cfg.enable_phmr_encoder else None
                    smplx_params = self.smpl_head(dense_embeddings, padded_decoded_tokens, smplx_feature)
                    smplx_params_list.append(smplx_params)
            
            predictions["pointmaps_invariant"] = pointmaps_invariant
            predictions["pointmaps_invariant_conf"] = pointmaps_invariant_conf
        
        return predictions

    def inference(
        self,
        batch
    ):
        images = batch["images"]
        # images: [10, 4, 3, 518, 518]
        
        aggregated_tokens_list, patch_start_idx = self.aggregator(images)
        B, S = images.shape[:2]

        predictions = dict()

        pointmaps_variant, pointmaps_variant_conf = self.point_head(
            aggregated_tokens_list, images, patch_start_idx
        )
        predictions["pointmaps_variant"] = pointmaps_variant
        predictions["pointmaps_variant_conf"] = pointmaps_variant_conf
        
        if self.cfg.enable_densepose:
            dp_map, dp_map_conf = self.densepose_head(
                aggregated_tokens_list, images, patch_start_idx
            )
            predictions["densepose_maps_variant_list"] = dp_map
            predictions["densepose_maps_conf_variant_list"] = dp_map_conf

        pose_enc_list = self.camera_head(aggregated_tokens_list)
        predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
        predictions["pose_enc_list"] = pose_enc_list
        image_hw = batch['images'].shape[-2:]
        pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pose_enc_list[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)

        if self.cfg.enable_smplx:
            B, S, C, H, W= batch["images"].shape
            if self.cfg.smplx_cfg.enable_phmr_encoder:
                image_embeddings = self.image_encoder(batch["images"].reshape(-1, C, H, W)) # torch.Size([B*S, 2048, 37, 37])
            else:
                image_embeddings = None

            sampled_masks_list = batch["human_mask_list"]
            sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(masks=sampled_masks_list)
            img_pe = self.prompt_encoder.get_dense_pe(size=dense_prompt_embeddings.shape[-2:])
            smplx_params, scale, geometry_feature = self.smpl_decoder(
                pred_intrinsics.reshape(B*S, 3, 3), 
                aggregated_tokens_list, 
                image_embeddings, 
                img_pe, 
                sparse_prompt_embeddings, 
                dense_prompt_embeddings, 
                crossperson=False,
                num_frames=S,
            )
            smplx_params = smplx_params.reshape(B, S, -1)
            scale = scale.reshape(B, S, -1)
            geometry_feature = geometry_feature.reshape(B, S, -1)

            predictions["smplx_params"] = smplx_params
            predictions["scale"] = scale
            predictions["geometry_feature"] = geometry_feature
        

        aggregated_tokens_list_dpt = aggregated_tokens_list
        if self.cfg.decoder_enable_mask == True:
            mask = batch["human_mask_list"].float()
            patch_h, patch_w = images.shape[-2] // self.aggregator.patch_size, images.shape[-1] // self.aggregator.patch_size
            # downsample to patch resolution
            patch_mask = F.interpolate(
                mask.view(B * S, 1, H, W),
                size=(patch_h, patch_w),
                mode="nearest"
            )  # (B*S, 1, patch_h, patch_w)
            patch_mask = patch_mask.view(B, S, patch_h * patch_w, 1)
            patch_start_idx = 6
            # aggregated_tokens_list:  24 torch.Size([10, 4, 1375, 2048])
            for layer_idx in self.point_head.intermediate_layer_idx:
                x = aggregated_tokens_list_dpt[layer_idx][:, :, patch_start_idx:] * patch_mask.to(aggregated_tokens_list_dpt[0].device)
                aggregated_tokens_list_dpt[layer_idx] = torch.cat((aggregated_tokens_list_dpt[layer_idx][:, :, :patch_start_idx], x), dim=2)

        pointmaps_variant, pointmaps_variant_conf = self.point_head(
            aggregated_tokens_list_dpt, images, patch_start_idx
        )

        predictions["pointmaps_variant"] = pointmaps_variant
        predictions["pointmaps_variant_conf"] = pointmaps_variant_conf
        
        return predictions

    def load_state_dict(self, ckpt, is_VGGT_static=False, **kw):

        if self.enable_smplx:
            phmr_pretrained_ckpt_path = self.cfg.smplx_cfg.PHMR_PRETRAINED_CKPT_PATH

            weight = torch.load(phmr_pretrained_ckpt_path, map_location='cuda', weights_only=True)
            ckpt_phmr = weight['state_dict']
            # model = model.load_state_dict(weight['state_dict'], strict=False)
            ckpt = ckpt | ckpt_phmr
        exclude = ["depth_head", "track_head", "smpl_decoder"]
        # don't load these VGGT heads as not needed
        ckpt = {k:v for k, v in ckpt.items() if k.split('.')[0] not in exclude}
        model = super().load_state_dict(ckpt, **kw)

        return model