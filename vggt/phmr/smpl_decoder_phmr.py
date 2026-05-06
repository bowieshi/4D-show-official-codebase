# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn
from torch.nn import functional as F
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from typing import Dict, List, Tuple, Type

from .common import LayerNorm2d
# from prompt_hmr.smpl_family import SMPLX

# SMPLX_MODEL_DIR = 'data/body_models/smplx/models/smplx'

class SMPLDecoder(nn.Module):
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        smpl_head_depth: int = 3,
        smpl_head_hidden_dim: int = 256,
        inverse_depth: bool=False,
        temporal_layers: int = 2,
        temporal_num_heads: int = 8,
        temporal_mlp_ratio: float = 4.0,
        temporal_dropout: float = 0.0,
        enable_temporal_tokens: bool = True,
    ) -> None:
        """
        Predicts SMPL given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          smpl_head_depth (int): the depth of the MLP used to predict smpl
          smpl_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict smpl
        """
        super().__init__()
        self.inverse_depth = inverse_depth
        self.transformer_dim = transformer_dim
        self.transformer = transformer
        self.smpl_token = nn.Embedding(2, transformer_dim) # smpl_loc
        self.scale_token = nn.Embedding(1, transformer_dim) # scale

        # self.intermediate_layer_idx = [23, 17, 11, 4]
        # self.adaptor = nn.Linear(transformer_dim * 2, transformer_dim)
        self.pose_head = MLP(transformer_dim, smpl_head_hidden_dim, 22*6, smpl_head_depth)
        self.shape_head = MLP(transformer_dim, smpl_head_hidden_dim, 10, smpl_head_depth)
        self.transl_head = MLP(transformer_dim, smpl_head_hidden_dim, 2, smpl_head_depth)
        self.depth_head = MLP(transformer_dim, smpl_head_hidden_dim, 1, smpl_head_depth)
        self.scale_head = MLP(transformer_dim, smpl_head_hidden_dim, 1, smpl_head_depth)

        self.enable_temporal_tokens = enable_temporal_tokens and temporal_layers > 0
        if self.enable_temporal_tokens:
            temporal_ff_dim = int(transformer_dim * temporal_mlp_ratio)
            temporal_encoder_layer = nn.TransformerEncoderLayer(
                d_model=transformer_dim,
                nhead=temporal_num_heads,
                dim_feedforward=temporal_ff_dim,
                dropout=temporal_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_token_transformer = nn.TransformerEncoder(
                temporal_encoder_layer,
                num_layers=temporal_layers,
            )
            self.temporal_token_norm = nn.LayerNorm(transformer_dim)
        else:
            self.temporal_token_transformer = nn.Identity()
            self.temporal_token_norm = nn.Identity()

        self.initialize()

    def _prepare_geometry_embeddings(
        self,
        geometry_embeddings: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ):
        if geometry_embeddings is None:
            return None

        def _normalize_single(feature: torch.Tensor) -> torch.Tensor:
            if feature.dim() == 5:
                b, s = feature.shape[:2]
                feature = feature.reshape(b * s, *feature.shape[2:])

            if feature.dim() != 4:
                raise ValueError(f"Expected geometry feature with 4D/5D shape, got {tuple(feature.shape)}")

            if feature.shape[1] == self.transformer_dim:
                normalized = feature
            elif feature.shape[-1] == self.transformer_dim:
                normalized = feature.permute(0, 3, 1, 2)
            else:
                raise ValueError(
                    f"Geometry channel dim does not match transformer dim={self.transformer_dim}. "
                    f"Got shape {tuple(feature.shape)}"
                )

            if normalized.shape[0] == 1 and batch_size > 1:
                normalized = normalized.repeat(batch_size, 1, 1, 1)

            if normalized.shape[0] != batch_size:
                raise ValueError(
                    f"Geometry batch mismatch: got {normalized.shape[0]}, expected {batch_size}"
                )

            return normalized.to(device)

        if torch.is_tensor(geometry_embeddings):
            return _normalize_single(geometry_embeddings)

        if isinstance(geometry_embeddings, (list, tuple)):
            normalized_list = [_normalize_single(feat) for feat in geometry_embeddings]
            if len(normalized_list) == 0:
                return None
            return normalized_list

        raise TypeError(f"Unsupported geometry embedding type: {type(geometry_embeddings)}")

    def _apply_temporal_token_transformer(
        self,
        token_embeddings: torch.Tensor,
        num_frames: int,
    ) -> torch.Tensor:
        if not self.enable_temporal_tokens or num_frames is None or num_frames <= 1:
            return token_embeddings

        # Input shape: [B*S, 3, dim] where B is batch_size, S is num_frames
        total_frames, num_tokens, token_dim = token_embeddings.shape
        if total_frames % num_frames != 0:
            raise ValueError(
                f"Temporal token reshape mismatch: total_frames={total_frames}, num_frames={num_frames}"
            )

        batch_size = total_frames // num_frames
        
        # Reshape to [B, S, 3, dim]
        token_seq = token_embeddings.view(batch_size, num_frames, num_tokens, token_dim)
        
        # Transpose to [B, 3, S, dim], then reshape to [B*3, S, dim]
        # This processes each token type independently, with batch_size*3 sequences
        token_seq = token_seq.permute(0, 2, 1, 3).contiguous()
        token_seq = token_seq.view(batch_size * num_tokens, num_frames, token_dim)
        
        # Apply temporal transformer - processes temporal dimension per token type without crossing batches
        token_seq = self.temporal_token_transformer(token_seq)
        token_seq = self.temporal_token_norm(token_seq)
        
        # Reshape back to [B, 3, S, dim], then transpose to [B, S, 3, dim]
        token_seq = token_seq.view(batch_size, num_tokens, num_frames, token_dim)
        token_seq = token_seq.permute(0, 2, 1, 3).contiguous()
        
        # Reshape back to [B*S, 3, dim]
        token_seq = token_seq.view(total_frames, num_tokens, token_dim)

        return token_seq

    @staticmethod
    def _share_scale_token_across_frames(scale_token: torch.Tensor, num_frames: int) -> torch.Tensor:
        if num_frames is None or num_frames <= 1:
            return scale_token

        # Input shape: [B*S, dim] where B is batch_size, S is num_frames
        total_frames, token_dim = scale_token.shape
        if total_frames % num_frames != 0:
            raise ValueError(
                f"Scale token reshape mismatch: total_frames={total_frames}, num_frames={num_frames}"
            )

        batch_size = total_frames // num_frames
        
        # Reshape to [B, S, dim]
        scale_token = scale_token.view(batch_size, num_frames, token_dim)
        
        # Compute mean across frames for each batch: [B, 1, dim]
        shared_scale_token = scale_token.mean(dim=1, keepdim=True)
        
        # Expand back to [B, S, dim] - share the same value across all frames
        shared_scale_token = shared_scale_token.expand(-1, num_frames, -1)
        
        # Make contiguous and reshape back to [B*S, dim]
        return shared_scale_token.contiguous().view(total_frames, token_dim)

    def forward(
        self,
        cam_int: torch.Tensor,
        geometry_embeddings: torch.Tensor,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        crossperson: bool,
        num_frames: int = None,
        save_attn: bool = False,
        attn_output_dir: str = "./output_attn",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.
        """

        # cam_int:  torch.Size([20, 3, 3])
        # aggregated_tokens_list:  24 torch.Size([4, 5, 1375, 2048])
        # image_embeddings:  torch.Size([20, 1024, 37, 37])
        # image_pe:  torch.Size([1, 1024, 37, 37])
        # sparse_prompt_embeddings:  torch.Size([20, 0, 1024])
        # dense_prompt_embeddings:  torch.Size([4, 5, 1024, 37, 37])

        # Concatenate output tokens
        smpl_tokens = self.smpl_token.weight
        scale_token = self.scale_token.weight
        output_tokens = torch.cat((smpl_tokens, scale_token), dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # src = image_embeddings.reshape(B * S, dim, patch_H, patch_W)
        # Expand per-image data in batch direction to be per-mask
        # src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        src = image_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)

        if dense_prompt_embeddings is not None:
            src = src + dense_prompt_embeddings
        # src:  torch.Size([50, 1024, 37, 37])
        geometry_embeddings_list = []
        if num_frames is None and geometry_embeddings is not None and geometry_embeddings.dim() == 5:
            num_frames = geometry_embeddings.shape[1]

        geometry_embeddings = geometry_embeddings.reshape(-1, *geometry_embeddings.shape[2:]) if geometry_embeddings is not None else None
        if geometry_embeddings is not None:
            for i in range(4):
                geometry_embeddings_list.append(geometry_embeddings)
        # Run the transformer
        if save_attn:
            hs, src, attn_outputs = self.transformer(
                src,
                pos_src,
                geometry_embeddings_list,
                tokens,
                crossperson=crossperson,
                return_attn=True,
            )
            self._save_attention_heatmaps(attn_outputs, attn_output_dir)
        else:
            hs, src = self.transformer(src, pos_src, geometry_embeddings_list, tokens, crossperson=crossperson)

        token_embeddings = hs[:, :3, :]
        token_embeddings = self._apply_temporal_token_transformer(token_embeddings, num_frames)
        smpl_token, loc_token, scale_token = token_embeddings.permute(1, 0, 2)
        scale_token = self._share_scale_token_across_frames(scale_token, num_frames)

        # Predictions
        pose = self.pose_head(smpl_token) + self.init_pose
        shape = self.shape_head(smpl_token) + self.init_betas
        depth_c = self.depth_head(loc_token) + self.init_depth
        transl_c = self.transl_head(loc_token) + self.init_transl
        scale_logits = self.scale_head(scale_token) + self.init_scale
        scale = F.softplus(scale_logits)

        transl = self.decode_transl(cam_int, transl_c, depth_c)
        
        smplx_params = torch.cat([pose, transl, shape], dim=-1)
        # scale_token:  torch.Size([30, 1024])
        # scale_token after sharing:  torch.Size([30, 1024])
        # smplx_params:  torch.Size([30, 145])
        # scale:  torch.Size([30, 1])

        return smplx_params, scale
    

    def decode_transl(self, cam_int, transl, depth):
        focal = cam_int[:, 0, 0]
        px, py = transl.unbind(-1)
        pz = depth.unbind(-1)[0]

        if self.inverse_depth:
            pz = 1 / (pz + 1e-6)

        tx = px * pz
        ty = py * pz
        tz = pz * focal / 1000
        t_full = torch.stack([tx, ty, tz], dim=-1)

        return t_full

    def _save_attention_heatmaps(self, attn_outputs: Dict[str, List[torch.Tensor]], output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)

        token_names = ["smpl", "loc", "scale"]
        image_attn_layers = attn_outputs.get("token_to_image", [])
        geometry_attn_layers = attn_outputs.get("token_to_geometry", [])
        final_image_maps = attn_outputs.get("final_token_to_image", None)
        final_geometry_maps = attn_outputs.get("final_token_to_geometry", None)
        num_layers = min(len(image_attn_layers), len(geometry_attn_layers))

        for layer_idx in range(num_layers):
            image_maps = image_attn_layers[layer_idx]
            geometry_maps = geometry_attn_layers[layer_idx]
            if image_maps.shape[0] == 0:
                continue

            image_maps = image_maps.detach().float().cpu().numpy()
            geometry_maps = geometry_maps.detach().float().cpu().numpy()

            for batch_idx in range(image_maps.shape[0]):
                sample_dir = os.path.join(output_dir, f"sample_{batch_idx:04d}")
                os.makedirs(sample_dir, exist_ok=True)
                num_tokens = min(image_maps.shape[1], len(token_names))

                for token_idx in range(num_tokens):
                    token_name = token_names[token_idx]
                    self._write_single_heatmap(
                        image_maps[batch_idx, token_idx],
                        os.path.join(sample_dir, f"layer_{layer_idx}_token_{token_name}_to_image.png"),
                        title=f"Layer {layer_idx} | Token: {token_name} | Cross-Attn to Image Patches",
                    )
                    self._write_single_heatmap(
                        geometry_maps[batch_idx, token_idx],
                        os.path.join(sample_dir, f"layer_{layer_idx}_token_{token_name}_to_geometry.png"),
                        title=f"Layer {layer_idx} | Token: {token_name} | Cross-Attn to Geometry Patches",
                    )

        if final_image_maps is not None and final_geometry_maps is not None:
            final_image_maps = final_image_maps.detach().float().cpu().numpy()
            final_geometry_maps = final_geometry_maps.detach().float().cpu().numpy()

            for batch_idx in range(final_image_maps.shape[0]):
                sample_dir = os.path.join(output_dir, f"sample_{batch_idx:04d}")
                os.makedirs(sample_dir, exist_ok=True)
                num_tokens = min(final_image_maps.shape[1], len(token_names))

                for token_idx in range(num_tokens):
                    token_name = token_names[token_idx]
                    self._write_single_heatmap(
                        final_image_maps[batch_idx, token_idx],
                        os.path.join(sample_dir, f"final_layer_token_{token_name}_to_image.png"),
                        title=f"Final Layer | Token: {token_name} | Cross-Attn to Image Patches",
                    )
                    self._write_single_heatmap(
                        final_geometry_maps[batch_idx, token_idx],
                        os.path.join(sample_dir, f"final_layer_token_{token_name}_to_geometry.png"),
                        title=f"Final Layer | Token: {token_name} | Cross-Attn to Geometry Patches",
                    )

    @staticmethod
    def _write_single_heatmap(attn_map_2d: np.ndarray, save_path: str, title: str) -> None:
        attn_min = float(attn_map_2d.min())
        attn_max = float(attn_map_2d.max())

        if attn_max > attn_min:
            attn_norm = (attn_map_2d - attn_min) / (attn_max - attn_min)
        else:
            attn_norm = np.zeros_like(attn_map_2d)

        fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=150)
        im = ax.imshow(attn_norm, cmap="magma", vmin=0.0, vmax=1.0, origin="upper")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Patch X")
        ax.set_ylabel("Patch Y")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Normalized Attention", rotation=90)
        ax.text(
            0.01,
            0.01,
            f"min={attn_min:.4f}, max={attn_max:.4f}",
            transform=ax.transAxes,
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 3},
        )
        fig.tight_layout()
        fig.savefig(save_path)
        plt.close(fig)
    

    def initialize(self,):
        if self.inverse_depth:
            init_depth = torch.tensor([[1/10.]])
        else:
            init_depth = torch.tensor([[10.]])

        init_transl = torch.tensor([[0,0]])
        init_betas = torch.zeros([1,10])
        init_pose = torch.cat([torch.tensor([[1.,0,0,0,-1,0]]),
                               torch.tensor([[1.,0,0,0,1,0]]).tile(21)], dim=1)
        init_scale = torch.tensor([[1.0]])

        self.register_buffer('init_pose', init_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_transl', init_transl)
        self.register_buffer('init_depth', init_depth)
        self.register_buffer('init_scale', init_scale)

        nn.init.xavier_uniform_(self.pose_head.layers[-1].weight, gain=0.01)
        nn.init.xavier_uniform_(self.shape_head.layers[-1].weight, gain=0.01)
        nn.init.xavier_uniform_(self.transl_head.layers[-1].weight, gain=0.01)
        nn.init.xavier_uniform_(self.depth_head.layers[-1].weight, gain=0.01)

        nn.init.constant_(self.pose_head.layers[-1].bias, 0)
        nn.init.constant_(self.shape_head.layers[-1].bias, 0)
        nn.init.constant_(self.transl_head.layers[-1].bias, 0)
        nn.init.constant_(self.depth_head.layers[-1].bias, 0)


# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x