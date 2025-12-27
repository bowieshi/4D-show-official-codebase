# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggt.layers import Mlp
from vggt.layers.block import Block
from vggt.heads.head_act import activate_smpl


class SMPLHead(nn.Module):
    """
    SMPLHead predicts smpl parameters from token representations using iterative refinement.

    It applies a series of transformer blocks (the "trunk") to dedicated camera tokens.
    """

    def __init__(
        self,
        dim_in: int = 2048,
        trunk_depth: int = 4,
        smpl_encoding_type: str = "smpl",
        num_heads: int = 16,
        mlp_ratio: int = 4,
        init_values: float = 0.01,
        pose_act: str = "linear",
        trans_act: str = "linear",
        betas_act: str = "linear", 
    ):
        super().__init__()

        if smpl_encoding_type == "smpl":
            # pose: 144
            # betas: 10
            # trans: 3
            pose, trans, betas = 144, 3, 10
            self.target_dim = pose + trans + betas
        else:
            raise ValueError(f"Unsupported camera encoding type: {smpl_encoding_type}")

        self.pose_act = pose_act
        self.trans_act = trans_act
        self.betas_act = betas_act
        self.trunk_depth = trunk_depth

        # Build the trunk using a sequence of transformer blocks.
        self.trunk = nn.Sequential(
            *[
                Block(dim=dim_in, num_heads=num_heads, mlp_ratio=mlp_ratio, init_values=init_values)
                for _ in range(trunk_depth)
            ]
        )

        # Normalizations for camera token and trunk output.
        self.token_norm = nn.LayerNorm(dim_in)
        self.trunk_norm = nn.LayerNorm(dim_in)
        self.embed_smpl = nn.Linear(self.target_dim, dim_in)

        # Module for producing modulation parameters: shift, scale, and a gate.
        self.smplLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim_in, 3 * dim_in, bias=True))

        # Adaptive layer normalization without affine parameters.
        self.adaln_norm = nn.LayerNorm(dim_in, elementwise_affine=False, eps=1e-6)
        self.smpl_branch = Mlp(in_features=dim_in, hidden_features=dim_in // 2, out_features=self.target_dim, drop=0)

        
        mean_params = np.load("/home/boaoshi/.cache/4DHumans/data/smpl_mean_params.npz")
        # pose: 144
        # shape: 10
        # cam: 3
        init_body_pose = torch.from_numpy(mean_params['pose'].astype(np.float32)).unsqueeze(0)
        init_betas = torch.from_numpy(mean_params['shape'].astype('float32')).unsqueeze(0)
        init_cam = torch.from_numpy(mean_params['cam'].astype(np.float32)).unsqueeze(0)
        self.register_buffer('init_body_pose', init_body_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_cam', init_cam)

    def forward(self, aggregated_tokens_list: list, num_iterations: int = 4) -> list:
        """
        Forward pass to predict smpl parameters.

        Args:
            aggregated_tokens_list (list): List of token tensors from the network;
                the last tensor is used for prediction.
            num_iterations (int, optional): Number of iterative refinement steps. Defaults to 4.

        Returns:
            list: A list of predicted camera encodings (post-activation) from each iteration.
        """
        # Use tokens from the last block for smpl prediction.
        tokens = aggregated_tokens_list[-1]

        # Extract the smpl tokens
        smpl_tokens = tokens[:, :, 1]
        smpl_tokens = self.token_norm(smpl_tokens)
        
        pred_smpl_enc_list = self.trunk_fn(smpl_tokens, num_iterations)
        return pred_smpl_enc_list
    
    def trunk_fn(self, smpl_tokens: torch.Tensor, num_iterations: int) -> list:
        """
        Iteratively refine camera pose predictions.

        Args:
            smpl_tokens (torch.Tensor): Normalized camera tokens with shape [B, S, C].
            num_iterations (int): Number of refinement iterations.

        Returns:
            list: List of activated camera encodings from each iteration.
        """
        B, S, C = smpl_tokens.shape
        pred_smpl_enc = None
        pred_smpl_enc_list = []

        for _ in range(num_iterations):
            # Use a learned empty pose for the first iteration.
            if pred_smpl_enc is None:
                module_input = self.embed_smpl(torch.cat([self.init_body_pose.expand(B, S, -1), self.init_cam.expand(B, S, -1), self.init_betas.expand(B, S, -1)], dim=-1))
            else:
                # Detach the previous prediction to avoid backprop through time.
                pred_smpl_enc = pred_smpl_enc.detach()
                module_input = self.embed_smpl(pred_smpl_enc)

            # Generate modulation parameters and split them into shift, scale, and gate components.
            shift_msa, scale_msa, gate_msa = self.smplLN_modulation(module_input).chunk(3, dim=-1)

            # Adaptive layer normalization and modulation.
            smpl_tokens_modulated = gate_msa * modulate(self.adaln_norm(smpl_tokens), shift_msa, scale_msa)
            smpl_tokens_modulated = smpl_tokens_modulated + smpl_tokens

            smpl_tokens_modulated = self.trunk(smpl_tokens_modulated)
            # Compute the delta update for the pose encoding.
            pred_smpl_enc_delta = self.smpl_branch(self.trunk_norm(smpl_tokens_modulated))

            if pred_smpl_enc is None:
                pred_smpl_enc = pred_smpl_enc_delta
            else:
                pred_smpl_enc = pred_smpl_enc + pred_smpl_enc_delta

            # Apply final activation functions for translation, quaternion, and field-of-view.
            activated_smpl = activate_smpl(
                pred_smpl_enc, pose_act=self.pose_act, trans_act=self.trans_act, betas_act=self.betas_act
            )
            pred_smpl_enc_list.append(activated_smpl)

        return pred_smpl_enc_list


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Modulate the input tensor using scaling and shifting parameters.
    """
    # modified from https://github.com/facebookresearch/DiT/blob/796c29e532f47bba17c5b9c5eb39b9354b8b7c64/models.py#L19
    return x * (1 + scale) + shift
