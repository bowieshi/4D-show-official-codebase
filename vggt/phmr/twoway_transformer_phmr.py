# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor, nn
import torch.nn.functional as F

import math
import numpy as np
from typing import Dict, List, Tuple, Type
from einops import rearrange
import cv2
import os
# from xformers.ops import memory_efficient_attention

from .common import MLPBlock


def _init_attention_from_source(target_attn: nn.Module, source_attn: nn.Module) -> None:
    target_attn.load_state_dict(source_attn.state_dict())


class TwoWayTransformer(nn.Module):
    def __init__(
        self,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        attention_block: str = 'twoway'
    ) -> None:
        """
        A transformer decoder that attends to an input image using
        queries whose positional embedding is supplied.

        Args:
          depth (int): number of layers in the transformer
          embedding_dim (int): the channel dimension for the input embeddings
          num_heads (int): the number of heads for multihead attention. Must
            divide embedding_dim
          mlp_dim (int): the channel dimension internal to the MLP block
          activation (nn.Module): the activation to use in the MLP block
        """
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList()

        if attention_block == 'twoway':
            attention_block = TwoWayAttentionBlock
        elif attention_block == 'cross-person' or 'cross-person' in attention_block:
            attention_block = CrossPersonAttentionBlock

        for i in range(depth):
            self.layers.append(
                attention_block(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                )
            )

        self.final_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.final_attn_scale_token_to_geometry = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        _init_attention_from_source(self.final_attn_scale_token_to_geometry, self.final_attn_token_to_image)
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        image_embedding: Tensor,
        image_pe: Tensor,
        geometry_embeddings_list: list,
        point_embedding: Tensor,
        crossperson: bool,
        use_geometry_attention: bool = True,
        disable_image_attn_token_indices: Tuple[int, ...] = (),
        return_attn: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
          image_embedding (torch.Tensor): image to attend to. Should be shape
            B x embedding_dim x h x w for any h and w.
          image_pe (torch.Tensor): the positional encoding to add to the image. Must
            have the same shape as image_embedding.
          point_embedding (torch.Tensor): the embedding to add to the query points.
            Must have shape B x N_points x embedding_dim for any N_points.

        Returns:
          torch.Tensor: the processed point_embedding
          torch.Tensor: the processed image_embedding
        """
        # BxCxHxW -> BxHWxC == B x N_image_tokens x C
        bs, c, h, w = image_embedding.shape
        hmr_feature_size= h * w
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        geometry_enabled = use_geometry_attention and geometry_embeddings_list is not None and len(geometry_embeddings_list) > 0

        if geometry_enabled:
            geometry_hw_list = [(g.shape[2], g.shape[3]) for g in geometry_embeddings_list]
            geometry_embeddings_list = [g.flatten(2).permute(0, 2, 1) for g in geometry_embeddings_list]
        else:
            geometry_hw_list = []

        # Prepare queries
        queries = point_embedding
        keys = image_embedding
        if geometry_enabled:
            keys = torch.cat((keys, torch.zeros_like(geometry_embeddings_list[0])), dim=1)
            image_pe = torch.cat((image_pe, torch.zeros_like(geometry_embeddings_list[0])), dim=1)

        token_to_image_attn_list: List[Tensor] = []
        token_to_geometry_attn_list: List[Tensor] = []
        num_learnable_tokens = min(3, point_embedding.shape[1])
        blocked_token_indices = tuple(
            idx for idx in disable_image_attn_token_indices if 0 <= idx < point_embedding.shape[1]
        )

        # Apply transformer blocks and final layernorm
        for i in range(self.depth):
            if geometry_enabled:
                keys[:, hmr_feature_size:] = geometry_embeddings_list[i]
            if return_attn:
                queries, keys, token_to_all_attn = self.layers[i](
                    queries=queries,
                    keys=keys,
                    query_pe=point_embedding,
                    key_pe=image_pe,
                    crossperson=crossperson,
                    image_token_count=hmr_feature_size if geometry_enabled else None,
                    blocked_token_indices=blocked_token_indices,
                    return_attn=True,
                )
                token_to_all_attn = token_to_all_attn.mean(dim=1)
                token_to_image_attn = token_to_all_attn[:, :num_learnable_tokens, :hmr_feature_size]

                token_to_image_attn_list.append(
                    token_to_image_attn.view(bs, num_learnable_tokens, h, w)
                )
                if geometry_enabled:
                    token_to_geometry_attn = token_to_all_attn[:, :num_learnable_tokens, hmr_feature_size:]
                    geom_h, geom_w = geometry_hw_list[i]
                    token_to_geometry_attn_list.append(
                        token_to_geometry_attn.view(bs, num_learnable_tokens, geom_h, geom_w)
                    )
            else:
                queries, keys = self.layers[i](
                    queries=queries,
                    keys=keys,
                    query_pe=point_embedding,
                    key_pe=image_pe,
                    crossperson=crossperson,
                    image_token_count=hmr_feature_size if geometry_enabled else None,
                    blocked_token_indices=blocked_token_indices,
                )

        # Apply the final attention layer from the points to the image
        q = queries + point_embedding
        k = keys + image_pe
        if return_attn:
            attn_out, final_token_to_all_attn = self.final_attn_token_to_image(q=q, k=k, v=keys, return_attn=True)
        else:
            attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)

        if len(blocked_token_indices) > 0:
            attn_out = attn_out.clone()
            attn_out[:, blocked_token_indices, :] = 0.0
            if return_attn:
                final_token_to_all_attn = final_token_to_all_attn.clone()
                final_token_to_all_attn[:, :, blocked_token_indices, :] = 0.0

        if geometry_enabled and 2 not in blocked_token_indices and queries.shape[1] > 2 and keys.shape[1] > hmr_feature_size:
            q_scale = q[:, 2:3, :]
            k_geom = k[:, hmr_feature_size:, :]
            v_geom = keys[:, hmr_feature_size:, :]

            if return_attn:
                scale_attn_out, final_scale_to_geometry_attn = self.final_attn_scale_token_to_geometry(
                    q=q_scale,
                    k=k_geom,
                    v=v_geom,
                    return_attn=True,
                )
                final_token_to_all_attn = final_token_to_all_attn.clone()
                final_token_to_all_attn[:, :, 2:3, :hmr_feature_size] = 0.0
                final_token_to_all_attn[:, :, 2:3, hmr_feature_size:] = final_scale_to_geometry_attn
            else:
                scale_attn_out = self.final_attn_scale_token_to_geometry(q=q_scale, k=k_geom, v=v_geom)

            attn_out = attn_out.clone()
            attn_out[:, 2:3, :] = scale_attn_out

        queries = queries + attn_out
        queries = self.norm_final_attn(queries)

        if return_attn:
            final_token_to_all_attn = final_token_to_all_attn.mean(dim=1)
            final_token_to_image = final_token_to_all_attn[:, :num_learnable_tokens, :hmr_feature_size]
            final_token_to_geometry = None
            if geometry_enabled:
                final_token_to_geometry = final_token_to_all_attn[:, :num_learnable_tokens, hmr_feature_size:]
                geom_h_last, geom_w_last = geometry_hw_list[-1]

            attn_outputs: Dict[str, List[Tensor]] = {
                "token_to_image": token_to_image_attn_list,
                "token_to_geometry": token_to_geometry_attn_list,
                "final_token_to_image": final_token_to_image.view(bs, num_learnable_tokens, h, w),
                "final_token_to_geometry": final_token_to_geometry.view(bs, num_learnable_tokens, geom_h_last, geom_w_last) if final_token_to_geometry is not None else None,
            }
            return queries, keys, attn_outputs

        return queries, keys


class TwoWayAttentionBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        """
        A transformer block with four layers: (1) self-attention of sparse
        inputs, (2) cross attention of sparse inputs to dense inputs, (3) mlp
        block on sparse inputs, and (4) cross attention of dense inputs to sparse
        inputs.

        Arguments:
          embedding_dim (int): the channel dimension of the embeddings
          num_heads (int): the number of heads in the attention layers
          mlp_dim (int): the hidden dimension of the mlp block
          activation (nn.Module): the activation of the mlp block
          skip_first_layer_pe (bool): skip the PE on the first layer
        """
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        self.cross_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.cross_attn_scale_token_to_geometry = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        _init_attention_from_source(self.cross_attn_scale_token_to_geometry, self.cross_attn_token_to_image)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )

        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        query_pe: Tensor,
        key_pe: Tensor,
        **kwargs,
    ) -> Tuple[Tensor, Tensor]:
        return_attn = kwargs.get("return_attn", False)
        image_token_count = kwargs.get("image_token_count", None)
        blocked_token_indices = kwargs.get("blocked_token_indices", ())

        # Self attention block
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        # Cross attention block, tokens attending to image embedding
        q = queries + query_pe
        k = keys + key_pe
        if return_attn:
            attn_out, token_to_all_attn = self.cross_attn_token_to_image(q=q, k=k, v=keys, return_attn=True)
        else:
            attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)

        if len(blocked_token_indices) > 0:
            attn_out = attn_out.clone()
            attn_out[:, blocked_token_indices, :] = 0.0
            if return_attn:
                token_to_all_attn = token_to_all_attn.clone()
                token_to_all_attn[:, :, blocked_token_indices, :] = 0.0

        if image_token_count is not None and 2 not in blocked_token_indices and queries.shape[1] > 2 and keys.shape[1] > image_token_count:
            q_scale = q[:, 2:3, :]
            k_geom = k[:, image_token_count:, :]
            v_geom = keys[:, image_token_count:, :]

            if return_attn:
                scale_attn_out, scale_to_geometry_attn = self.cross_attn_scale_token_to_geometry(
                    q=q_scale,
                    k=k_geom,
                    v=v_geom,
                    return_attn=True,
                )
                token_to_all_attn = token_to_all_attn.clone()
                token_to_all_attn[:, :, 2:3, :image_token_count] = 0.0
                token_to_all_attn[:, :, 2:3, image_token_count:] = scale_to_geometry_attn
            else:
                scale_attn_out = self.cross_attn_scale_token_to_geometry(q=q_scale, k=k_geom, v=v_geom)

            attn_out = attn_out.clone()
            attn_out[:, 2:3, :] = scale_attn_out

        queries = queries + attn_out
        queries = self.norm2(queries)

        # MLP block
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # Cross attention block, image embedding attending to tokens
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        if return_attn:
            return queries, keys, token_to_all_attn

        return queries, keys
    
    
class CrossPersonAttentionBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        """
        A transformer block with four layers: (1) self-attention of sparse
        inputs, (2) cross attention of sparse inputs to dense inputs, (3) mlp
        block on sparse inputs, and (4) cross attention of dense inputs to sparse
        inputs.

        Arguments:
          embedding_dim (int): the channel dimension of the embeddings
          num_heads (int): the number of heads in the attention layers
          mlp_dim (int): the hidden dimension of the mlp block
          activation (nn.Module): the activation of the mlp block
          skip_first_layer_pe (bool): skip the PE on the first layer
        """
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        self.cross_person_attn = Attention(embedding_dim, num_heads)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.cross_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.cross_attn_scale_token_to_geometry = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        _init_attention_from_source(self.cross_attn_scale_token_to_geometry, self.cross_attn_token_to_image)
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm4 = nn.LayerNorm(embedding_dim)
        
        self.norm5 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        
        self.skip_first_layer_pe = skip_first_layer_pe
        self.pe = PositionalEncoding(embedding_dim)


    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        query_pe: Tensor,
        key_pe: Tensor,
        crossperson: bool,
        image_token_count: int = None,
        blocked_token_indices: Tuple[int, ...] = (),
        return_attn: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        # Token-Prompt Attention
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        # BUDDI style cross-person attention
        if crossperson == True:
            q = queries + query_pe
            q = rearrange(q[:,:2], 'b n d -> n b d')
            q_m = rearrange(self.pe(q), 'n b d -> 1 (b n) d')
            queries_m = rearrange(queries[:,:2], 'b n d -> 1 (b n) d')

            attn_out = self.cross_person_attn(q=q_m, k=q_m, v=queries_m)
            attn_out = rearrange(attn_out, '1 (b n) d -> b n d', n=2)
            queries[:,:2] = queries[:,:2] + attn_out
            queries = self.norm2(queries)

        # Token-Image Attention
        q = queries + query_pe
        k = keys + key_pe
        if return_attn:
            attn_out, token_to_all_attn = self.cross_attn_token_to_image(q=q, k=k, v=keys, return_attn=True)
        else:
            attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)

        if len(blocked_token_indices) > 0:
            attn_out = attn_out.clone()
            attn_out[:, blocked_token_indices, :] = 0.0
            if return_attn:
                token_to_all_attn = token_to_all_attn.clone()
                token_to_all_attn[:, :, blocked_token_indices, :] = 0.0

        if image_token_count is not None and 2 not in blocked_token_indices and queries.shape[1] > 2 and keys.shape[1] > image_token_count:
            q_scale = q[:, 2:3, :]
            k_geom = k[:, image_token_count:, :]
            v_geom = keys[:, image_token_count:, :]

            if return_attn:
                scale_attn_out, scale_to_geometry_attn = self.cross_attn_scale_token_to_geometry(
                    q=q_scale,
                    k=k_geom,
                    v=v_geom,
                    return_attn=True,
                )
                token_to_all_attn = token_to_all_attn.clone()
                token_to_all_attn[:, :, 2:3, :image_token_count] = 0.0
                token_to_all_attn[:, :, 2:3, image_token_count:] = scale_to_geometry_attn
            else:
                scale_attn_out = self.cross_attn_scale_token_to_geometry(q=q_scale, k=k_geom, v=v_geom)

            attn_out = attn_out.clone()
            attn_out[:, 2:3, :] = scale_attn_out

        queries = queries + attn_out
        queries = self.norm3(queries)

        # MLP block
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm4(queries)

        # Image-Token Attention
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm5(keys)

        if return_attn:
            return queries, keys, token_to_all_attn

        return queries, keys
    


class Attention(nn.Module):
    """
    An attention layer that allows for downscaling the size of the embedding
    after projection to queries, keys, and values.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        downsample_rate: int = 2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert self.internal_dim % num_heads == 0, "num_heads must divide embedding_dim."

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)


    # def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    #     # Project
    #     q = self.q_proj(q)
    #     k = self.k_proj(k)
    #     v = self.v_proj(v)

    #     B, N, C = q.shape

    #     # (B, N, H, D) → (B, H, N, D)
    #     q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
    #     k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
    #     v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)

    #     # Safe attention
    #     x = F.scaled_dot_product_attention(
    #         q, k, v,
    #         dropout_p=0.0,
    #         is_causal=False
    #     )

    #     # Merge heads
    #     x = rearrange(x, "b h n d -> b n (h d)")

    #     return self.out_proj(x)
    def forward(self, q: Tensor, k: Tensor, v: Tensor, return_attn=False):

        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        B, Nq, C = q.shape
        Nk = k.shape[1]

        # reshape
        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads)

        d = q.shape[-1]

        # compute attention
        attn = torch.matmul(q, k.transpose(-2, -1)) / (d ** 0.5)
        attn = attn.softmax(dim=-1)

        x = torch.matmul(attn, v)

        # merge heads
        x = rearrange(x, "b h n d -> b n (h d)")

        out = self.out_proj(x)

        if return_attn:
            return out, attn

        return out


class PositionalEncoding(nn.Module):
    """
    Positional encoding form attention is all you need.
    """
    def __init__(self, dim, max_positions=100):
        super(PositionalEncoding, self).__init__()

        # Not a parameter
        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(max_positions, dim))

    def _get_sinusoid_encoding_table(self, max_positions, dim):
        ''' Sinusoid position encoding table '''
        # TODO: make it with torch instead of numpy

        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / dim) for hid_j in range(dim)]

        sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(max_positions)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def forward(self, x):
        return x + self.pos_table[:, :x.shape[1]].clone().detach()
