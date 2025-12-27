# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, Union, List, Dict, Any

from vggt.layers import PatchEmbed
from vggt.layers.block import Block
from vggt.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from vggt.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
from vggt.layers import Mlp

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


class HumanFeatureFuseNet(nn.Module):
    """
    Human Feature Fusion Network

    Args:
        img_size (int): Image size in pixels.
    """

    def __init__(
        self, 
        latent_dim=1024, 
        dropout=0.1,
        imgseq_dim=1024,
        cliffcam_dim=3,

    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.imgseq_dim = imgseq_dim
        self.cliffcam_dim = cliffcam_dim

        self.learned_pos_linear = nn.Linear(2, 32)
        self.learned_pos_params = nn.Parameter(torch.randn(17, 32), requires_grad=True)
        self.embed_noisyobs = Mlp(
            17 * 32, hidden_features=self.latent_dim * 2, out_features=self.latent_dim, drop=dropout
        )

        self._build_condition_embedder()

        # self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        # self.position_getter = PositionGetter() if self.rope is not None else None


    def _build_condition_embedder(self):
        latent_dim = self.latent_dim
        dropout = self.dropout
        self.cliffcam_embedder = nn.Sequential(
            nn.Linear(self.cliffcam_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Linear(latent_dim, latent_dim)),
        )
        if self.imgseq_dim > 0:
            self.imgseq_embedder = nn.Sequential(
                nn.LayerNorm(self.imgseq_dim),
                zero_module(nn.Linear(self.imgseq_dim, latent_dim)),
            )
    
    def forward(self, f_imgseq: torch.Tensor, f_cliffcam: torch.Tensor, f_noisyobs: torch.Tensor) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            f_imgseq: (B, L, C)
            f_cliffcam: (B, L, 3), CLIFF-Cam parameters (bbx-detection in the full-image)
            f_noisyobs: (B, L, C), nosiy pose observation
        """

        B, L, J, C = f_noisyobs.shape
        assert J == 17 and C == 3

        # Main token from observation (2D pose)
        f_noisyobs = f_noisyobs.clone()
        visible_mask = f_noisyobs[..., [2]] > 0.5  # (B, L, J, 1)
        f_noisyobs[~visible_mask[..., 0]] = 0  # set low-conf to all zeros
        f_obs = self.learned_pos_linear(f_noisyobs[..., :2])  # (B, L, J, 32)
        f_obs = f_obs * visible_mask + self.learned_pos_params.repeat(B, L, 1, 1) * ~visible_mask
        x = self.embed_noisyobs(f_obs.view(B, L, -1))  # (B, L, J*32) -> (B, L, C)

        # Condition
        f_to_add = []
        f_to_add.append(self.cliffcam_embedder(f_cliffcam))
        if f_imgseq is not None and hasattr(self, "imgseq_embedder"):
            f_to_add.append(self.imgseq_embedder(f_imgseq))

        for f_delta in f_to_add:
            x = x + f_delta
        
        return x.reshape(B, L, 1, self.latent_dim)  # (B, L, 1, C)

        # # Setup length and make padding mask
        # assert B == length.size(0)
        # pmask = ~length_to_mask(length, L)  # (B, L)

        # if L > self.max_len:
        #     attnmask = torch.ones((L, L), device=x.device, dtype=torch.bool)
        #     for i in range(L):
        #         min_ind = max(0, i - self.max_len // 2)
        #         max_ind = min(L, i + self.max_len // 2)
        #         max_ind = max(self.max_len, max_ind)
        #         min_ind = min(L - self.max_len, min_ind)
        #         attnmask[i, min_ind:max_ind] = False
        # else:
        #     attnmask = None