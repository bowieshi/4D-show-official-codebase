# # Copyright (c) Meta Platforms, Inc. and affiliates.
# # All rights reserved.
# #
# # This source code is licensed under the license found in the
# # LICENSE file in the root directory of this source tree.

# import math
# import os

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torchvision.transforms import Normalize, ToTensor, Compose
# from huggingface_hub import PyTorchModelHubMixin  # used for model hub

# from typing import List, Tuple

# from vggt.models.aggregator import Aggregator
# from vggt.heads.camera_head import CameraHead
# from vggt.heads.dpt_head import DPTHead
# from vggt.heads.utils import create_uv_grid, position_grid_to_embed
# from vggt.utils.pose_enc import pose_encoding_to_extri_intri
# from vggt.models.mask_encoder import MaskEncoder

# from ..phmr.prompt_encoder import PromptEncoder
# from ..phmr.smpl_decoder_phmr import SMPLDecoder
# from ..phmr.twoway_transformer_phmr import TwoWayTransformer
# from ..phmr.image_encoder import ImageEncoder
# from ..phmr.camera_embed import CameraEncoder
# # from trellis.models.sparse_structure_flow import ModulatedMultiViewCond
# import random

# import numpy as np

# def freeze_all_params(modules):
#     for module in modules:
#         try:
#             for n, param in module.named_parameters():
#                 param.requires_grad = False
#         except AttributeError:
#             # module is directly a parameter
#             module.requires_grad = False


# class SpatialRefineUpsample(nn.Module):
#     """
#     Bilinear upsample + zero-init conv projection
#     Projects: src_dim → tgt_dim
#     """
#     def __init__(self, src_dim, tgt_dim, tgt_size):
#         super().__init__()
#         self.tgt_size = tgt_size

#         self.refine = nn.Conv2d(
#             src_dim,
#             tgt_dim,
#             kernel_size=3,
#             padding=1
#         )

#         # # Zero init → initial branch output = 0
#         # nn.init.zeros_(self.refine.weight)
#         # nn.init.zeros_(self.refine.bias)

#     def forward(self, x):
#         # x: (B, C, H, W)
#         x = F.interpolate(
#             x,
#             size=(self.tgt_size, self.tgt_size),
#             mode="bilinear",
#             align_corners=False
#         )
#         x = self.refine(x)
#         return x

# class StablePatchwiseGeometryInjector(nn.Module):
#     """
#     4-layer patchwise VGGT feature injection into HMR feature.
#     """
#     def __init__(self, src_dim=2048, tgt_dim=1024, src_size=37, tgt_size=64, num_layers=4, intermediate_layer_idx=[23, 17, 11, 4]):
#         super().__init__()
#         self.src_dim = src_dim
#         self.tgt_dim = tgt_dim
#         self.src_size = src_size
#         self.tgt_size = tgt_size
#         self.num_layers = num_layers
#         self.intermediate_layer_idx = intermediate_layer_idx
        
#         # Normalize over correct VGGT channel dim
#         self.norms = nn.ModuleList([
#             nn.LayerNorm(src_dim)
#             for _ in range(num_layers)
#         ])

#         # Spatial + channel projection
#         self.upsamplers = nn.ModuleList([
#             SpatialRefineUpsample(src_dim, tgt_dim, tgt_size)
#             for _ in range(num_layers)
#         ])

#         # Zero-init scalar gates
#         # self.alpha = nn.Parameter(torch.zeros(num_layers))


#     def forward(
#         self,
#         vggt_feats_list: List[torch.Tensor],  # 4 x (B,37,37,C)
#         patch_start_idx: int
#     ) -> torch.Tensor:

#         feature_list = []
#         B, S, patch_n, dim = vggt_feats_list[0].shape

#         for i, layer_idx in enumerate(self.intermediate_layer_idx):

#             vggt_feats = vggt_feats_list[layer_idx][:, :, patch_start_idx:].reshape(B*S, self.src_size, self.src_size, self.src_dim)
#             # ----- normalize for stable distribution -----
#             vggt_feats = self.norms[i](vggt_feats)
#             # ----- convert to (B,C,H,W) -----
#             vggt_feats = vggt_feats.permute(0, 3, 1, 2)
#             # ----- spatially align -----
#             vggt_feats = self.upsamplers[i](vggt_feats)
#             # ----- back to (B,H,W,C) -----
#             vggt_feats = vggt_feats.permute(0, 2, 3, 1)
#             # ----- gated patchwise addition -----
#             feature_list.append(vggt_feats)
#             # feature_list.append(self.alpha[i] * vggt_feats)

#         return feature_list


# class HumanMaskDepthTokenDecoder(nn.Module):
#     def __init__(
#         self,
#         feature_channels: int,
#         token_dim: int,
#         token_grid_size: int = 4,
#         crop_size: int = 16,
#         num_heads: int = 8,
#         pos_embed_ratio: float = 0.1,
#     ):
#         super().__init__()
#         self.token_dim = token_dim
#         self.token_grid_size = token_grid_size
#         self.crop_size = crop_size
#         self.pos_embed_ratio = pos_embed_ratio
#         self.num_blocks = 4
#         num_tokens = token_grid_size * token_grid_size

#         self.mask_tokens = nn.Parameter(torch.randn(1, num_tokens, token_dim) * 0.02)

#         self.memory_proj = nn.Conv2d(feature_channels, token_dim, kernel_size=1, stride=1, padding=0)
#         self.memory_norm = nn.LayerNorm(token_dim)

#         self.cross_norms = nn.ModuleList([nn.LayerNorm(token_dim) for _ in range(self.num_blocks)])
#         self.cross_attns = nn.ModuleList(
#             [nn.MultiheadAttention(embed_dim=token_dim, num_heads=num_heads, batch_first=True) for _ in range(self.num_blocks)]
#         )

#         self.self_norms = nn.ModuleList([nn.LayerNorm(token_dim) for _ in range(self.num_blocks)])
#         self.self_attns = nn.ModuleList(
#             [nn.MultiheadAttention(embed_dim=token_dim, num_heads=num_heads, batch_first=True) for _ in range(self.num_blocks)]
#         )

#         self.ffn_norms = nn.ModuleList([nn.LayerNorm(token_dim) for _ in range(self.num_blocks)])
#         self.ffns = nn.ModuleList(
#             [
#                 nn.Sequential(
#                     nn.Linear(token_dim, token_dim * 4),
#                     nn.GELU(),
#                     nn.Linear(token_dim * 4, token_dim),
#                 )
#                 for _ in range(self.num_blocks)
#             ]
#         )

#         # Relative position bias for cross attention between token grid and memory map.
#         # Shape: [(2g-1), (2g-1)], where g is token_grid_size.
#         rel_bias_size = 2 * token_grid_size - 1
#         self.rel_pos_bias_table = nn.Parameter(torch.zeros(rel_bias_size, rel_bias_size))

#         token_ys = torch.arange(token_grid_size)
#         token_xs = torch.arange(token_grid_size)
#         token_yy, token_xx = torch.meshgrid(token_ys, token_xs, indexing="ij")
#         self.register_buffer("token_coords", torch.stack([token_yy, token_xx], dim=-1).reshape(-1, 2), persistent=False)

#         ch4 = max(token_dim // 8, 32)
#         ch3 = max(token_dim // 4, 64)
#         ch2 = max(token_dim // 2, 128)
#         self.crop_decoder = nn.Sequential(
#             nn.ConvTranspose2d(token_dim, ch2, kernel_size=2, stride=2),
#             nn.GELU(),
#             nn.ConvTranspose2d(ch2, ch3, kernel_size=2, stride=2),
#             nn.GELU(),
#             nn.Conv2d(ch3, ch4, kernel_size=3, stride=1, padding=1),
#             nn.GELU(),
#             nn.Conv2d(ch4, 2, kernel_size=1, stride=1, padding=0),
#         )

#     def _build_2d_pos_embed(self, h: int, w: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
#         pos_grid = create_uv_grid(w, h, aspect_ratio=float(w) / float(h), dtype=dtype, device=device)
#         pos_embed = position_grid_to_embed(pos_grid, self.token_dim)
#         pos_embed = pos_embed * self.pos_embed_ratio
#         return pos_embed.reshape(1, h * w, self.token_dim)

#     def _build_cross_attn_rel_bias(self, mem_h: int, mem_w: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
#         # Project memory positions to the token-grid index space, then build relative offsets.
#         g = self.token_grid_size
#         mem_ys = torch.arange(mem_h, device=device, dtype=torch.float32)
#         mem_xs = torch.arange(mem_w, device=device, dtype=torch.float32)
#         mem_y_idx = ((mem_ys + 0.5) * g / mem_h - 0.5).round().long().clamp(0, g - 1)
#         mem_x_idx = ((mem_xs + 0.5) * g / mem_w - 0.5).round().long().clamp(0, g - 1)
#         mem_yy, mem_xx = torch.meshgrid(mem_y_idx, mem_x_idx, indexing="ij")
#         mem_coords = torch.stack([mem_yy, mem_xx], dim=-1).reshape(-1, 2)

#         rel = self.token_coords[:, None, :] - mem_coords[None, :, :]
#         rel = rel + (g - 1)
#         rel_y = rel[..., 0].clamp(0, 2 * g - 2)
#         rel_x = rel[..., 1].clamp(0, 2 * g - 2)
#         rel_bias = self.rel_pos_bias_table[rel_y, rel_x]
#         return rel_bias.to(dtype=dtype)

#     def _square_bboxes_from_masks(self, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#         n, h, w = masks.shape
#         bboxes = torch.zeros(n, 4, dtype=torch.long, device=masks.device)
#         valid = torch.zeros(n, dtype=torch.bool, device=masks.device)

#         max_side = min(h, w)
#         for i in range(n):
#             ys, xs = torch.where(masks[i] > 0.5)
#             if ys.numel() == 0:
#                 continue

#             xmin, xmax = xs.min().item(), xs.max().item()
#             ymin, ymax = ys.min().item(), ys.max().item()
#             box_w = xmax - xmin + 1
#             box_h = ymax - ymin + 1
#             side = max(box_w, box_h)
#             side = max(1, min(side, max_side))

#             cx = 0.5 * (xmin + xmax)
#             cy = 0.5 * (ymin + ymax)
#             x0 = int(round(cx - side / 2))
#             y0 = int(round(cy - side / 2))

#             x0 = max(0, min(x0, w - side))
#             y0 = max(0, min(y0, h - side))
#             x1 = x0 + side
#             y1 = y0 + side

#             bboxes[i] = torch.tensor([x0, y0, x1, y1], dtype=torch.long, device=masks.device)
#             valid[i] = True

#         return bboxes, valid

#     def _to_heatmap_rgb(self, attn_map: np.ndarray) -> np.ndarray:
#         attn_map = np.clip(attn_map, 0.0, 1.0)
#         r = np.clip(1.5 - np.abs(4.0 * attn_map - 3.0), 0.0, 1.0)
#         g = np.clip(1.5 - np.abs(4.0 * attn_map - 2.0), 0.0, 1.0)
#         b = np.clip(1.5 - np.abs(4.0 * attn_map - 1.0), 0.0, 1.0)
#         return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

#     def _save_cross_attention_maps(
#         self,
#         cross_attn_weights: List[torch.Tensor],
#         mem_h: int,
#         mem_w: int,
#         save_dir: str,
#         prefix: str,
#         max_vis_samples: int = None,
#     ) -> None:
#         from PIL import Image

#         if len(cross_attn_weights) == 0:
#             return

#         os.makedirs(save_dir, exist_ok=True)
#         n = cross_attn_weights[0].shape[0]
#         sample_count = n if max_vis_samples is None else min(n, max_vis_samples)

#         token_grid = self.token_grid_size
#         num_tokens = token_grid * token_grid
#         cell_size = 128
#         pad = 6
#         canvas_h = token_grid * cell_size + (token_grid + 1) * pad
#         canvas_w = token_grid * cell_size + (token_grid + 1) * pad

#         for sample_idx in range(sample_count):
#             for layer_idx, layer_attn in enumerate(cross_attn_weights):
#                 # layer_attn: [N, heads, num_tokens, mem_h * mem_w]
#                 token_attn = layer_attn[sample_idx].mean(dim=0)  # [num_tokens, mem_h * mem_w]
#                 token_attn = token_attn.reshape(num_tokens, mem_h, mem_w).numpy()

#                 canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
#                 for token_idx in range(num_tokens):
#                     attn_map = token_attn[token_idx]
#                     attn_min = float(attn_map.min())
#                     attn_max = float(attn_map.max())
#                     denom = max(attn_max - attn_min, 1e-8)
#                     attn_norm = (attn_map - attn_min) / denom
#                     heatmap = self._to_heatmap_rgb(attn_norm)

#                     tile = Image.fromarray(heatmap).resize((cell_size, cell_size), Image.BILINEAR)
#                     row = token_idx // token_grid
#                     col = token_idx % token_grid
#                     y0 = pad + row * (cell_size + pad)
#                     x0 = pad + col * (cell_size + pad)
#                     canvas[y0 : y0 + cell_size, x0 : x0 + cell_size] = np.array(tile)

#                 out_path = os.path.join(
#                     save_dir,
#                     f"{prefix}_sample{sample_idx:03d}_layer{layer_idx:02d}.png",
#                 )
#                 Image.fromarray(canvas).save(out_path)

#     def forward(
#         self,
#         feature: torch.Tensor,
#         masks: torch.Tensor,
#         visualize_cross_attention: bool = False,
#         attn_save_dir: str = "output_attn/depth_token_cross_attn",
#         attn_prefix: str = "inference",
#         max_vis_samples: int = None,
#     ):
#         # feature: [B, S, C, H, W] - single layer feature from VGGT depth DPT
#         # masks: [B, S, H, W]
#         # Outputs crop predictions for the mask region

#         b, s, h, w = masks.shape
#         n = b * s

#         tokens = self.mask_tokens.expand(n, -1, -1)
#         token_pos_embed = self._build_2d_pos_embed(
#             h=self.token_grid_size,
#             w=self.token_grid_size,
#             dtype=tokens.dtype,
#             device=tokens.device,
#         )
        
#         # Process single feature layer
#         feat = feature.reshape(n, *feature.shape[2:])
#         mem_h, mem_w = feat.shape[-2], feat.shape[-1]
#         memory = self.memory_proj(feat)
#         memory = memory.flatten(2).transpose(1, 2)
#         memory = memory + self._build_2d_pos_embed(
#             h=mem_h,
#             w=mem_w,
#             dtype=memory.dtype,
#             device=memory.device,
#         )

#         kv = self.memory_norm(memory)
#         rel_attn_bias = self._build_cross_attn_rel_bias(mem_h, mem_w, dtype=tokens.dtype, device=tokens.device)
#         cross_attn_weights = []

#         for block_idx in range(self.num_blocks):
#             q = self.cross_norms[block_idx](tokens + token_pos_embed)
#             attn_out, attn_weights = self.cross_attns[block_idx](
#                 q,
#                 kv,
#                 kv,
#                 need_weights=visualize_cross_attention,
#                 average_attn_weights=False,
#                 attn_mask=rel_attn_bias,
#             )
#             tokens = tokens + attn_out
#             if visualize_cross_attention and attn_weights is not None:
#                 cross_attn_weights.append(attn_weights.detach().float().cpu())

#             q_self = self.self_norms[block_idx](tokens + token_pos_embed)
#             self_out, _ = self.self_attns[block_idx](q_self, q_self, q_self, need_weights=False)
#             tokens = tokens + self_out

#             tokens = tokens + self.ffns[block_idx](self.ffn_norms[block_idx](tokens))

#         token_map = tokens.transpose(1, 2).reshape(n, self.token_dim, self.token_grid_size, self.token_grid_size)
#         crop_logits = self.crop_decoder(token_map)
#         crop_depth = torch.exp(crop_logits[:, :1])
#         crop_conf = 1.0 + torch.exp(crop_logits[:, 1])

#         masks_flat = masks.reshape(n, h, w)
#         bboxes, valid = self._square_bboxes_from_masks(masks_flat)

#         crop_depth = crop_depth.permute(0, 2, 3, 1).reshape(b, s, self.crop_size, self.crop_size, 1)
#         crop_conf = crop_conf.reshape(b, s, self.crop_size, self.crop_size)
#         bboxes = bboxes.reshape(b, s, 4)
#         valid = valid.reshape(b, s)

#         if visualize_cross_attention:
#             self._save_cross_attention_maps(
#                 cross_attn_weights,
#                 mem_h=mem_h,
#                 mem_w=mem_w,
#                 save_dir=attn_save_dir,
#                 prefix=attn_prefix,
#                 max_vis_samples=max_vis_samples,
#             )

#         return crop_depth, crop_conf, bboxes, valid

# from PIL import Image, ImageOps
# def pad_image(img, IMG_SIZE=896, zoom=None):
#     size = np.array([img.shape[1], img.shape[0]])
#     scale = IMG_SIZE / max(size)
#     offset = (IMG_SIZE - scale * size) / 2

#     img_pil = Image.fromarray(img)
#     img_pil = ImageOps.contain(img_pil, (IMG_SIZE,IMG_SIZE))
#     img_pil = ImageOps.pad(img_pil, size=(IMG_SIZE,IMG_SIZE))

#     img = np.array(img_pil)
#     return img
#     item['cam_int_original'] = item['cam_int'].clone()
#     item['cam_int'] = item['cam_int'].mean(dim=0, keepdim=True)
#     item['cam_int'][:,:2] *= scale
#     item['cam_int'][:,:2,-1] += offset
#     item['cam_int'][:,:2] /= zoom

#     if item['boxes'] is not None:
#         item['boxes'][:,:4] *= scale
#         item['boxes'][:,:2] += offset
#         item['boxes'][:,2:4] += offset

#         zoom_offset = (IMG_SIZE - int(zoom * IMG_SIZE)) / 2
#         item['boxes'][:,:4] -= zoom_offset
#         item['boxes'][:,:4] /= zoom
#         item['boxes'][:,:4] = item['boxes'][:,:4].clip(0, IMG_SIZE)

#     if item['kpts'] is not None:
#         kpts = item['kpts'].clone()
#         kpts[:,:,:2] *= scale
#         kpts[:,:,:2] += offset
#         item['kpts'] = kpts

#     item['image_scale'] = scale
#     item['image_offset'] = offset

#     return item



# _UNITS = ('', ' K', ' M', ' B', ' T')          # U+202F = thin-space for nicer look

# def pretty_int(n: int) -> str:
#     """Abbreviate a non-negative integer (0 → 0, 12_345 → '12.3 K')."""
#     assert n >= 0, 'pretty_int() expects a non-negative int'
#     if n < 1_000:
#         return f'{n:,}'
#     exp = int(math.log10(n) // 3)        # group of 3 digits
#     exp = min(exp, len(_UNITS) - 1)      # cap at trillions
#     value = n / 10 ** (3 * exp)
#     return f'{value:.1f}'.rstrip('0').rstrip('.') + _UNITS[exp]

# def print_module_size(module, name):
#     size_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
#     size = sum(p.numel() for p in module.parameters())
#     print(f"{name} size: {pretty_int(size_trainable)}/{pretty_int(size)} MB")

# class VGGT(nn.Module, PyTorchModelHubMixin):
#     def __init__(self, cfg, img_size=518, patch_size=14, embed_dim=1024, mode="train"):
#         super().__init__()
#         self.cfg = cfg
#         self.mode = mode
#         self.human_depth_projected_channels = [1024, 1024, 512, 256]
#         self.human_depth_feature_layer_idx = 2
#         self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
#         self.intermediate_layer_idx = [4, 11, 17, 23]
#         self.camera_head = CameraHead(dim_in=2 * embed_dim)
#         self.point_head = None
#         self.depth_head = None
#         self.depth_mask_head = None
#         self.densepose_head = None
#         self.human_depth_token_decoder = None
#         self.depth_mask_feature_fusers = None
#         self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
#         # if self.cfg.stage == "pretrain" or self.mode == "inference":
#         self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
#         if cfg.enable_densepose:
#             self.densepose_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="linear", conf_activation="sigmoid", intermediate_layer_idx=[0, 1, 2, 3]) if cfg.enable_densepose else None
#         human_depth_feature_channels = self.depth_head.projects[self.human_depth_feature_layer_idx].out_channels
#         # self.human_depth_token_decoder = HumanMaskDepthTokenDecoder(
#         #     feature_channels=human_depth_feature_channels,
#         #     token_dim=embed_dim,
#         #     token_grid_size=4,
#         #     crop_size=16,
#         #     num_heads=8,
#         # )
#         if cfg.enable_vggt_mask_encoder:
#             self.depth_mask_feature_fusers = nn.Conv2d(
#                 human_depth_feature_channels + 2 * embed_dim,
#                 human_depth_feature_channels,
#                 kernel_size=1,
#                 stride=1,
#                 padding=0,
#             )
#         # elif self.cfg.stage == "finetune" and self.mode == "training":
#         #     self.depth_mask_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
#         self.enable_vggt_mask_encoder = cfg.enable_vggt_mask_encoder
#         if self.enable_vggt_mask_encoder:
#             self.mask_encoder = MaskEncoder(embed_dim=2 * embed_dim, image_embedding_size=(img_size // patch_size, img_size // patch_size))

#         self.enable_smplx = cfg.enable_smplx

#         if self.enable_smplx:
#             backbone = cfg.smplx_cfg.BACKBONE
#             hmr_patch_size = cfg.smplx_cfg.PATCH_SIZE
#             image_size = cfg.smplx_cfg.IMG_SIZE
#             image_embedding_size = cfg.smplx_cfg.IMG_SIZE // cfg.smplx_cfg.PATCH_SIZE
#             prompt_embed_dim = cfg.smplx_cfg.EMBED_DIM
#             decoder_depth = cfg.smplx_cfg.DECODER_DEPTH
#             regressor_depth = cfg.smplx_cfg.REGRESSOR_DEPTH
#             mlp_dim = cfg.smplx_cfg.MLP_DIM
#             inverse_depth = cfg.smplx_cfg.INVERSE_DEPTH
#             decoder_attention = cfg.smplx_cfg.TRANSFORMER
#             mask_prompt = cfg.smplx_cfg.MASK_PROMPT
#             prompt_type = cfg.smplx_cfg.PROMPT_TYPE
#             # phmr_encoder_pretrained_path = cfg.smplx_cfg.PHMR_PRETRAINED_CKPT_PATH
            
#             self.prompt_encoder = PromptEncoder(
#                 embed_dim=prompt_embed_dim,
#                 input_image_size=(image_size, image_size),
#                 image_embedding_size=(image_embedding_size, image_embedding_size),
#                 clip_encoder=None,
#                 mask_prompt=mask_prompt
#             ) if cfg.enable_smplx else None

#             # SMPL Decoder
#             transformer=TwoWayTransformer(
#                 depth=decoder_depth,
#                 embedding_dim=prompt_embed_dim,
#                 mlp_dim=mlp_dim,
#                 num_heads=8,
#                 attention_block=decoder_attention
#             ) if cfg.enable_smplx else None
#             self.smpl_decoder = SMPLDecoder(
#                 transformer=transformer,
#                 transformer_dim=prompt_embed_dim,
#                 smpl_head_hidden_dim=prompt_embed_dim,
#                 smpl_head_depth=regressor_depth,
#                 inverse_depth=inverse_depth,
#             ) if cfg.enable_smplx else None
            
#             self.image_encoder = ImageEncoder(backbone, prompt_embed_dim) if cfg.smplx_cfg.enable_phmr_encoder else None
#             self.cam_encoder = CameraEncoder(patch_size=hmr_patch_size, img_size=image_size)

#             # set default camera intrinsics based on image size, can be overridden by dataset-specific intrinsics if provided in the batch
#             h, w = 896, 896
#             self.cam_int = torch.tensor([[[(h**2+w**2)**0.5, 0, w/2.],
#                                      [0, (h**2+w**2)**0.5, h/2.],
#                                      [0, 0, 1]]])

#             # self.geometry_injector = StablePatchwiseGeometryInjector(
#             #     src_dim=2 * embed_dim,
#             #     tgt_dim=prompt_embed_dim,
#             #     src_size=img_size // patch_size,
#             #     tgt_size=image_embedding_size,
#             #     num_layers=4,
#             #     intermediate_layer_idx=[23, 17, 11, 4]
#             # )
#             # project from dim * 2 to dim
#             self.geometry_injector = nn.Linear(2 * embed_dim, prompt_embed_dim)


#         self.set_freeze()

#     def set_freeze(self):
#         to_be_frozen = [self.aggregator.patch_embed]
#         # if self.image_encoder is not None:
#         #     to_be_frozen.append(self.image_encoder.backbone)
#         #     to_be_frozen.append(self.image_encoder.neck)
#         freeze_all_params(to_be_frozen)
    
#     def sample_humans(self, batch):
#         # human_mask_list: B * [H, S, H, W]
#         # smplx_params_list: B * [H, S, 184]
#         B = len(batch["human_mask_list"])
#         sampled_masks_list = []
#         sampled_idx_list = []
#         for i in range(B):
#             H, S, res, _ = batch["human_mask_list"][i].shape
#             sampled_idx = random.randint(0, H-1)
#             sampled_masks_list.append(batch["human_mask_list"][i][sampled_idx])
#             sampled_idx_list.append(sampled_idx)
#         sampled_masks_list = torch.stack(sampled_masks_list, dim=0)
#         sampled_masks_list = sampled_masks_list.float()
#         sampled_idx_list = torch.tensor(sampled_idx_list, dtype=torch.int32)
#         # sampled_masks_list [B, S, H, W]
#         # sampled_idx_list [B]
#         return sampled_masks_list, sampled_idx_list

#     def _extract_inference_masks(self, batch, images):
#         if "human_mask_list" not in batch:
#             B, S, _, H, W = images.shape
#             return torch.zeros(B, S, H, W, device=images.device, dtype=images.dtype)

#         masks = batch["human_mask_list"]
#         if isinstance(masks, list):
#             sampled_masks = []
#             for i in range(len(masks)):
#                 sampled_masks.append(masks[i][0])
#             return torch.stack(sampled_masks, dim=0).to(images.device).float()

#         if torch.is_tensor(masks):
#             masks = masks.to(images.device).float()
#             if masks.dim() == 4:
#                 return masks
#             if masks.dim() == 5:
#                 return masks[:, 0]

#         B, S, _, H, W = images.shape
#         return torch.zeros(B, S, H, W, device=images.device, dtype=images.dtype)

#     def _fuse_depth_features_with_mask_embedding(self, depth_projected_features, mask_embedding, patch_h, patch_w):
#         if (
#             depth_projected_features is None
#             or mask_embedding is None
#             or self.depth_mask_feature_fusers is None
#         ):
#             return depth_projected_features

#         b, s = mask_embedding.shape[:2]
#         n = b * s
#         mask_map = mask_embedding.reshape(n, patch_h, patch_w, -1).permute(0, 3, 1, 2).contiguous()
#         feat_2d = depth_projected_features.reshape(n, *depth_projected_features.shape[2:])
#         feat_2d = self.depth_mask_feature_fusers(torch.cat([feat_2d, mask_map], dim=1))
#         return feat_2d.reshape(b, s, *feat_2d.shape[1:])

#     def forward(self, batch, images=None):
#         """
#         Forward pass of the VGGT model.

#         Args:
#             images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
#                 B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
#             query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
#                 Shape: [N, 2] or [B, N, 2], where N is the number of query points.
#                 Default: None

#         Returns:
#             dict: A dictionary containing the following predictions:
#                 - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
#                 - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
#                 - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
#                 - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
#                 - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
#                 - images (torch.Tensor): Original input images, preserved for visualization

#                 If query_points is provided, also includes:
#                 - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
#                 - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
#                 - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
#         """

#         # print_module_size(self.aggregator, "aggregator")
#         # print_module_size(self.camera_head, "camera_head")
#         # print_module_size(self.mask_encoder, "mask_encoder")
#         # print_module_size(self.depth_mask_head, "depth_mask_head")
#         # print_module_size(self.point_mask_head, "point_mask_head")

#         autocast_amp = torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)

#         if images is None:
#             images = batch["images"]
#         # images: [10, 4, 3, 518, 518]
        
#         with autocast_amp:
#             aggregated_tokens_list, patch_start_idx = self.aggregator(images)
#         B, S = images.shape[:2]

#         predictions = dict()

#         pose_enc_list = self.camera_head(aggregated_tokens_list)
#         predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
#         predictions["pose_enc_list"] = pose_enc_list
#         image_hw = batch['images'].shape[-2:]
#         pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pose_enc_list[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)

#         depth_projected_features = None
#         # if self.cfg.stage == "pretrain" and self.depth_head is not None:
#         depth, depth_conf, depth_projected_features = self.depth_head(
#             aggregated_tokens_list,
#             images=images,
#             patch_start_idx=patch_start_idx,
#             return_projected_features=True,
#         )
#         predictions["depth"] = depth
#         predictions["depth_conf"] = depth_conf
        
#         # if self.cfg.stage == "pretrain" and self.point_head is not None:
#         pointmaps_variant, pointmaps_variant_conf = self.point_head(
#             aggregated_tokens_list, images, patch_start_idx
#         )
#         predictions["pointmaps_variant"] = pointmaps_variant
#         predictions["pointmaps_variant_conf"] = pointmaps_variant_conf

#         sampled_masks_list, sampled_idx_list = self.sample_humans(batch)
#         human_masks = sampled_masks_list.to(images.device).float()
#         predictions["sampled_idx_list"] = sampled_idx_list
#         predictions["human_masks"] = human_masks  # Store for loss computation

#         B, S, C, H, W = images.shape
#         patch_h, patch_w = images.shape[-2] // self.aggregator.patch_size, images.shape[-1] // self.aggregator.patch_size
#         patch_mask = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h, patch_w), mode="nearest")
#         patch_mask = patch_mask.view(B, S, patch_h * patch_w)
        
#         mask_embedding = None
#         if self.enable_vggt_mask_encoder:
#             mask_encoder_input = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h * 4, patch_w * 4), mode="nearest")
#             mask_embedding = self.mask_encoder(mask_encoder_input)
#             mask_embedding = mask_embedding.permute(0, 2, 3, 1).reshape(B, S, patch_h * patch_w, -1)

#         masked_embeddings_list = []
#         for layer_idx in self.intermediate_layer_idx:
#             if self.cfg.direct_patch_mask == True:
#                 x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:] * patch_mask.unsqueeze(-1)
#             else:
#                 x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

#             if mask_embedding is not None:
#                 x = x + mask_embedding

#             # patch_mask = patch_mask if apply_mask is None else patch_mask * apply_mask[:, None, None]  # apply batch-level masking
#             # mask_embedding = self.mask_encoder(patch_mask.view(B*S, 1, patch_h * 4, patch_w * 4))
#             # mask_embedding:  torch.Size([50, 2048, 37, 37])                                                         
#             # x:  torch.Size([10, 5, 1369, 2048]) 
#             # mask_embedding = mask_embedding.permute(0, 2, 3, 1).reshape(B, S, patch_h * patch_w, -1)  # (B*S, patch_h, patch_w, embed_dim)
#             # x = fuse_net(x, mask_embedding)
#             masked_embeddings_list.append(x)

#         if self.cfg.enable_densepose and self.densepose_head is not None:
#             dp_map, dp_map_conf = self.densepose_head(masked_embeddings_list, images, patch_start_idx=0)
#             predictions["densepose_maps_variant_list"] = dp_map
#             predictions["densepose_maps_conf_variant_list"] = dp_map_conf
        
#         if self.cfg.enable_smplx:
#             B, S, C, H, W = images.shape
#             images_hmr = images.reshape(-1, C, H, W).permute(0, 2, 3, 1)
#             normalization = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#             images_resized = []
#             for i in range(images_hmr.shape[0]):
#                 images_resized.append(pad_image((images_hmr[i] * 255).cpu().numpy().astype(np.uint8), 896, None))

#             images_interpolate = torch.from_numpy(np.array(images_resized)).to(images.device).float().permute(0, 3, 1, 2) / 255.0
#             images_interpolate_normalized = normalization(images_interpolate)
#             if self.cfg.smplx_cfg.enable_phmr_encoder:
#                 image_embeddings = self.image_encoder(images_interpolate_normalized) # torch.Size([B*S, 2048, 64, 64])
#                 # cam_int_b = self.cam_int.expand(B*S, -1, -1).to(image_embeddings.device)
#                 cam_int_b = pred_intrinsics.reshape(B*S, 3, 3)
#                 image_embeddings = self.cam_encoder(image_embeddings, cam_int_b)
#             else:
#                 image_embeddings = None
            
#             sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(boxes=None, masks=human_masks.reshape(-1, *human_masks.shape[2:]))
#             img_pe = self.prompt_encoder.get_dense_pe()

#             smplx_params, scale = self.smpl_decoder(
#                 batch["intrinsics"].reshape(B*S, 3, 3).to(image_embeddings.device),
#                 masked_embeddings_list, 
#                 image_embeddings, 
#                 img_pe, 
#                 sparse_prompt_embeddings, 
#                 dense_prompt_embeddings, 
#                 crossperson=False
#             )
#             smplx_params = smplx_params.reshape(B, S, -1)
#             scale = scale.reshape(B, S, -1)
#             predictions["smplx_params"] = smplx_params
#             predictions["scale"] = scale
    
#         return predictions
    
#     def inference(self, batch, use_gt_intri=False):
#         autocast_amp = torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)

#         images = batch["images"]
#         human_masks = self._extract_inference_masks(batch, images)

#         with autocast_amp:
#             aggregated_tokens_list, patch_start_idx = self.aggregator(images)
#         B, S = images.shape[:2]

#         predictions = dict()

#         pose_enc_list = self.camera_head(aggregated_tokens_list)
#         predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
#         predictions["pose_enc_list"] = pose_enc_list
#         image_hw = images.shape[-2:]
#         pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pose_enc_list[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)

#         depth_projected_features = None
#         # if self.cfg.stage == "pretrain" and self.depth_head is not None:
#         depth, depth_conf, depth_projected_features = self.depth_head(
#             aggregated_tokens_list,
#             images=images,
#             patch_start_idx=patch_start_idx,
#             return_projected_features=True,
#         )
#         predictions["depth"] = depth
#         predictions["depth_conf"] = depth_conf

#         # if self.cfg.stage == "pretrain" and self.point_head is not None:
#         pointmaps_variant, pointmaps_variant_conf = self.point_head(
#             aggregated_tokens_list,
#             images,
#             patch_start_idx,
#         )
#         predictions["pointmaps_variant"] = pointmaps_variant
#         predictions["pointmaps_variant_conf"] = pointmaps_variant_conf

#         human_masks = human_masks.to(images.device).float()
#         predictions["human_masks"] = human_masks

#         B, S, C, H, W = images.shape
#         patch_h, patch_w = images.shape[-2] // self.aggregator.patch_size, images.shape[-1] // self.aggregator.patch_size
#         patch_mask = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h, patch_w), mode="nearest")
#         patch_mask = patch_mask.view(B, S, patch_h * patch_w)

#         mask_embedding = None
#         if self.enable_vggt_mask_encoder:
#             mask_encoder_input = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h * 4, patch_w * 4), mode="nearest")
#             mask_embedding = self.mask_encoder(mask_encoder_input)
#             mask_embedding = mask_embedding.permute(0, 2, 3, 1).reshape(B, S, patch_h * patch_w, -1)
        

#         masked_embeddings_list = []
#         for layer_idx in self.intermediate_layer_idx:
#             if self.cfg.direct_patch_mask == True:
#                 x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:] * patch_mask.unsqueeze(-1)
#             else:
#                 x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

#             if mask_embedding is not None:
#                 x = x + mask_embedding

#             masked_embeddings_list.append(x)


#         if self.cfg.enable_smplx:
#             B, S, C, H, W = images.shape
#             images_hmr = images.reshape(-1, C, H, W).permute(0, 2, 3, 1)
#             normalization = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#             images_resized = []
#             for i in range(images_hmr.shape[0]):
#                 images_resized.append(pad_image((images_hmr[i] * 255).cpu().numpy().astype(np.uint8), 896, None))

#             images_interpolate = torch.from_numpy(np.array(images_resized)).to(images.device).float().permute(0, 3, 1, 2) / 255.0
#             images_interpolate_normalized = normalization(images_interpolate)
#             if self.cfg.smplx_cfg.enable_phmr_encoder:
#                 image_embeddings = self.image_encoder(images_interpolate_normalized) # torch.Size([B*S, 2048, 64, 64])
#                 # cam_int_b = self.cam_int.expand(B*S, -1, -1).to(image_embeddings.device)
#                 cam_int_b = pred_intrinsics.reshape(B*S, 3, 3)
#                 image_embeddings = self.cam_encoder(image_embeddings, cam_int_b)
#             else:
#                 image_embeddings = None
            
#             sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(boxes=None, masks=human_masks.reshape(-1, *human_masks.shape[2:]))
#             img_pe = self.prompt_encoder.get_dense_pe()

#             smplx_params, scale = self.smpl_decoder(
#                 pred_intrinsics.reshape(B*S, 3, 3).to(image_embeddings.device),
#                 masked_embeddings_list, 
#                 image_embeddings, 
#                 img_pe, 
#                 sparse_prompt_embeddings, 
#                 dense_prompt_embeddings, 
#                 crossperson=False, 
#                 save_attn=False
#             )
#             smplx_params = smplx_params.reshape(B, S, -1)
#             scale = scale.reshape(B, S, -1)
#             predictions["smplx_params"] = smplx_params
#             predictions["scale"] = scale

#         return predictions
    
#     def filter_by_list(self, ckpt, include_list=None, exclude_list=None):
#         if include_list is not None:
#             ckpt = {k: v for k, v in ckpt.items() if any([inc in k for inc in include_list])}
#         if exclude_list is not None:
#             ckpt = {k: v for k, v in ckpt.items() if not any([exc in k for exc in exclude_list])}
#         return ckpt
    
#     def merge_with_overwrite(self, ckpt1, ckpt2):
#         # ckpt1 and ckpt2 are dicts of state_dicts, merge with ckpt2 overwriting ckpt1
#         merged_ckpt = {**ckpt1, **ckpt2}
#         return merged_ckpt

#     def load_state_dict(self, ckpt, **kw):
#         if self.enable_smplx:
#         #     # densepose_pretrained_ckpt_path = self.cfg.densepose_pretrain_ckpt_path
#         #     # weight = torch.load(densepose_pretrained_ckpt_path, map_location='cuda', weights_only=True)
#         #     # ckpt_head = self.filter_by_list(weight["model"], ["point_head", "depth_head", "densepose_head"])
#         #     # # merge without overwriting
#         #     # ckpt = self.merge_with_overwrite(ckpt,ckpt_head)

#             phmr_pretrained_ckpt_path = self.cfg.smplx_cfg.PHMR_PRETRAINED_CKPT_PATH

#             weight = torch.load(phmr_pretrained_ckpt_path, map_location='cuda', weights_only=True)
#             ckpt_phmr = weight['state_dict']
#             # model = model.load_state_dict(weight['state_dict'], strict=False)
#             ckpt_phmr = {k: v for k, v in ckpt_phmr.items() if k not in ckpt}
#             # merge without overwriting
#             ckpt = self.merge_with_overwrite(ckpt_phmr, ckpt)

#         exclude = ["track_head"]
#         # "smpl_decoder"
#         # don't load these VGGT heads as not needed
#         ckpt = {k:v for k, v in ckpt.items() if k.split('.')[0] not in exclude}
#         ckpt = {k:v for k, v in ckpt.items() if len(k.split('.')) > 1 and k.split('.')[1] != "clip_encoder"}
        
#         if self.cfg.stage == "finetune" and self.mode == "training":
#             new_ckpt = {}
#             for k, v in ckpt.items():
#                 if k.startswith("point_head"):
#                     new_k = k.replace("point_head", "point_mask_head")
#                     new_ckpt[new_k] = v
#                 elif k.startswith("depth_head"):
#                     new_k = k.replace("depth_head", "depth_mask_head")
#                     new_ckpt[new_k] = v
#                 elif k.startswith("densepose_head") and self.cfg.enable_densepose:
#                     new_k = k.replace("densepose_head", "densepose_mask_head")
#                     new_ckpt[new_k] = v
#                 else:
#                     new_ckpt[k] = v
#             ckpt = new_ckpt

#         model = super().load_state_dict(ckpt, **kw)

#         return model

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Normalize, ToTensor, Compose
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from typing import List

from vggt.models.aggregator import Aggregator
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.models.mask_encoder import MaskEncoder

from ..phmr.prompt_encoder import PromptEncoder
from ..phmr.smpl_decoder_phmr import SMPLDecoder
from ..phmr.twoway_transformer_phmr import TwoWayTransformer
from ..phmr.image_encoder import ImageEncoder
from ..phmr.camera_embed import CameraEncoder
# from trellis.models.sparse_structure_flow import ModulatedMultiViewCond
import random

import numpy as np

def freeze_all_params(modules):
    for module in modules:
        try:
            for n, param in module.named_parameters():
                param.requires_grad = False
        except AttributeError:
            # module is directly a parameter
            module.requires_grad = False


class SpatialRefineUpsample(nn.Module):
    """
    Bilinear upsample + zero-init conv projection
    Projects: src_dim → tgt_dim
    """
    def __init__(self, src_dim, tgt_dim, tgt_size):
        super().__init__()
        self.tgt_size = tgt_size

        self.refine = nn.Conv2d(
            src_dim,
            tgt_dim,
            kernel_size=3,
            padding=1
        )

        # # Zero init → initial branch output = 0
        # nn.init.zeros_(self.refine.weight)
        # nn.init.zeros_(self.refine.bias)

    def forward(self, x):
        # x: (B, C, H, W)
        x = F.interpolate(
            x,
            size=(self.tgt_size, self.tgt_size),
            mode="bilinear",
            align_corners=False
        )
        x = self.refine(x)
        return x

class StablePatchwiseGeometryInjector(nn.Module):
    """
    4-layer patchwise VGGT feature injection into HMR feature.
    """
    def __init__(self, src_dim=2048, tgt_dim=1024, src_size=37, tgt_size=64, num_layers=4, intermediate_layer_idx=[23, 17, 11, 4]):
        super().__init__()
        self.src_dim = src_dim
        self.tgt_dim = tgt_dim
        self.src_size = src_size
        self.tgt_size = tgt_size
        self.num_layers = num_layers
        self.intermediate_layer_idx = intermediate_layer_idx
        
        # Normalize over correct VGGT channel dim
        self.norms = nn.ModuleList([
            nn.LayerNorm(src_dim)
            for _ in range(num_layers)
        ])

        # Spatial + channel projection
        self.upsamplers = nn.ModuleList([
            SpatialRefineUpsample(src_dim, tgt_dim, tgt_size)
            for _ in range(num_layers)
        ])

        # Zero-init scalar gates
        # self.alpha = nn.Parameter(torch.zeros(num_layers))


    def forward(
        self,
        vggt_feats_list: List[torch.Tensor],  # 4 x (B,37,37,C)
        patch_start_idx: int
    ) -> torch.Tensor:

        feature_list = []
        B, S, patch_n, dim = vggt_feats_list[0].shape

        for i, layer_idx in enumerate(self.intermediate_layer_idx):

            vggt_feats = vggt_feats_list[layer_idx][:, :, patch_start_idx:].reshape(B*S, self.src_size, self.src_size, self.src_dim)
            # ----- normalize for stable distribution -----
            vggt_feats = self.norms[i](vggt_feats)
            # ----- convert to (B,C,H,W) -----
            vggt_feats = vggt_feats.permute(0, 3, 1, 2)
            # ----- spatially align -----
            vggt_feats = self.upsamplers[i](vggt_feats)
            # ----- back to (B,H,W,C) -----
            vggt_feats = vggt_feats.permute(0, 2, 3, 1)
            # ----- gated patchwise addition -----
            feature_list.append(vggt_feats)
            # feature_list.append(self.alpha[i] * vggt_feats)

        return feature_list

from PIL import Image, ImageOps
def pad_image(img, IMG_SIZE=896, zoom=None):
    size = np.array([img.shape[1], img.shape[0]])
    scale = IMG_SIZE / max(size)
    offset = (IMG_SIZE - scale * size) / 2

    img_pil = Image.fromarray(img)
    img_pil = ImageOps.contain(img_pil, (IMG_SIZE,IMG_SIZE))
    img_pil = ImageOps.pad(img_pil, size=(IMG_SIZE,IMG_SIZE))

    img = np.array(img_pil)
    return img
    item['cam_int_original'] = item['cam_int'].clone()
    item['cam_int'] = item['cam_int'].mean(dim=0, keepdim=True)
    item['cam_int'][:,:2] *= scale
    item['cam_int'][:,:2,-1] += offset
    item['cam_int'][:,:2] /= zoom

    if item['boxes'] is not None:
        item['boxes'][:,:4] *= scale
        item['boxes'][:,:2] += offset
        item['boxes'][:,2:4] += offset

        zoom_offset = (IMG_SIZE - int(zoom * IMG_SIZE)) / 2
        item['boxes'][:,:4] -= zoom_offset
        item['boxes'][:,:4] /= zoom
        item['boxes'][:,:4] = item['boxes'][:,:4].clip(0, IMG_SIZE)

    if item['kpts'] is not None:
        kpts = item['kpts'].clone()
        kpts[:,:,:2] *= scale
        kpts[:,:,:2] += offset
        item['kpts'] = kpts

    item['image_scale'] = scale
    item['image_offset'] = offset

    return item



_UNITS = ('', ' K', ' M', ' B', ' T')          # U+202F = thin-space for nicer look

def pretty_int(n: int) -> str:
    """Abbreviate a non-negative integer (0 → 0, 12_345 → '12.3 K')."""
    assert n >= 0, 'pretty_int() expects a non-negative int'
    if n < 1_000:
        return f'{n:,}'
    exp = int(math.log10(n) // 3)        # group of 3 digits
    exp = min(exp, len(_UNITS) - 1)      # cap at trillions
    value = n / 10 ** (3 * exp)
    return f'{value:.1f}'.rstrip('0').rstrip('.') + _UNITS[exp]

def print_module_size(module, name):
    size_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    size = sum(p.numel() for p in module.parameters())
    print(f"{name} size: {pretty_int(size_trainable)}/{pretty_int(size)} MB")

class VGGT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, cfg, img_size=518, patch_size=14, embed_dim=1024, mode="train"):
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.intermediate_layer_idx = [4, 11, 17, 23]
        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        if self.cfg.stage == "pretrain" or self.mode == "inference":
            self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
            self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")
            self.densepose_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="linear", conf_activation="sigmoid", intermediate_layer_idx=[0, 1, 2, 3]) if cfg.enable_densepose else None
            # self.human_mask_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="linear", conf_activation="sigmoid") if cfg.enable_densepose else None
        self.enable_vggt_mask_encoder = cfg.enable_vggt_mask_encoder
        if self.enable_vggt_mask_encoder:
            self.mask_encoder = MaskEncoder(embed_dim=2 * embed_dim, image_embedding_size=(img_size // patch_size, img_size // patch_size))
            # self.point_mask_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1", intermediate_layer_idx=[0, 1, 2, 3])
            # self.depth_mask_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1", intermediate_layer_idx=[0, 1, 2, 3])

        self.enable_smplx = cfg.enable_smplx

        if self.enable_smplx:
            backbone = cfg.smplx_cfg.BACKBONE
            hmr_patch_size = cfg.smplx_cfg.PATCH_SIZE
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
                clip_encoder=None,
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
            self.cam_encoder = CameraEncoder(patch_size=hmr_patch_size, img_size=image_size)

            # set default camera intrinsics based on image size, can be overridden by dataset-specific intrinsics if provided in the batch
            h, w = 896, 896
            self.cam_int = torch.tensor([[[(h**2+w**2)**0.5, 0, w/2.],
                                     [0, (h**2+w**2)**0.5, h/2.],
                                     [0, 0, 1]]])

            # self.geometry_injector = StablePatchwiseGeometryInjector(
            #     src_dim=2 * embed_dim,
            #     tgt_dim=prompt_embed_dim,
            #     src_size=img_size // patch_size,
            #     tgt_size=image_embedding_size,
            #     num_layers=4,
            #     intermediate_layer_idx=[23, 17, 11, 4]
            # )
            # project from dim * 2 to dim
            self.geometry_injector = nn.Linear(2 * embed_dim, prompt_embed_dim)


        self.set_freeze()

    def set_freeze(self):
        to_be_frozen = [self.aggregator.patch_embed]
        # if self.image_encoder is not None:
        #     to_be_frozen.append(self.image_encoder.backbone)
        #     to_be_frozen.append(self.image_encoder.neck)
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

    def _extract_inference_masks(self, batch, images):
        if "human_mask_list" not in batch:
            B, S, _, H, W = images.shape
            return torch.zeros(B, S, H, W, device=images.device, dtype=images.dtype)

        masks = batch["human_mask_list"]
        if isinstance(masks, list):
            sampled_masks = []
            for i in range(len(masks)):
                sampled_masks.append(masks[i][0])
            return torch.stack(sampled_masks, dim=0).to(images.device).float()

        if torch.is_tensor(masks):
            masks = masks.to(images.device).float()
            if masks.dim() == 4:
                return masks
            if masks.dim() == 5:
                return masks[:, 0]

        B, S, _, H, W = images.shape
        return torch.zeros(B, S, H, W, device=images.device, dtype=images.dtype)

    def forward(self, batch, images=None):
        """
        Forward pass of the VGGT model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
                Shape: [N, 2] or [B, N, 2], where N is the number of query points.
                Default: None

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization

                If query_points is provided, also includes:
                - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
                - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
                - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
        """

        # print_module_size(self.aggregator, "aggregator")
        # print_module_size(self.camera_head, "camera_head")
        # print_module_size(self.mask_encoder, "mask_encoder")
        # print_module_size(self.depth_mask_head, "depth_mask_head")
        # print_module_size(self.point_mask_head, "point_mask_head")

        autocast_amp = torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)

        if images is None:
            images = batch["images"]
        # images: [10, 4, 3, 518, 518]
        
        with autocast_amp:
            aggregated_tokens_list, patch_start_idx = self.aggregator(images)
        B, S = images.shape[:2]

        predictions = dict()

        pose_enc_list = self.camera_head(aggregated_tokens_list)
        predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
        predictions["pose_enc_list"] = pose_enc_list
        image_hw = batch['images'].shape[-2:]
        pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pose_enc_list[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)

        if self.cfg.stage == "pretrain" and self.depth_head is not None:
            depth, depth_conf = self.depth_head(
                aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
            )
            predictions["depth"] = depth
            predictions["depth_conf"] = depth_conf
        if self.cfg.stage == "pretrain" and self.point_head is not None:
            pointmaps_variant, pointmaps_variant_conf = self.point_head(
                aggregated_tokens_list, images, patch_start_idx
            )
            predictions["pointmaps_variant"] = pointmaps_variant
            predictions["pointmaps_variant_conf"] = pointmaps_variant_conf

        sampled_masks_list, sampled_idx_list = self.sample_humans(batch)
        human_masks = sampled_masks_list.to(images.device).float()
        masks = human_masks * 255.0
        predictions["sampled_idx_list"] = sampled_idx_list

        B, S, C, H, W = images.shape
        masks = (255 - masks) / 255.0

        # mask_prob = self.cfg.mask_prob
        # if mask_prob > 0: 
        #     # [B] batch level random masking
        #     apply_mask = torch.rand(B, device=images.device) < mask_prob
        #     predictions["apply_mask"] = apply_mask

        patch_h, patch_w = images.shape[-2] // self.aggregator.patch_size, images.shape[-1] // self.aggregator.patch_size
        patch_mask = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h, patch_w), mode="nearest")
        patch_mask = patch_mask.view(B, S, patch_h * patch_w)

        mask_embedding = None
        if self.enable_vggt_mask_encoder:
            mask_encoder_input = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h * 4, patch_w * 4), mode="nearest")
            mask_embedding = self.mask_encoder(mask_encoder_input)
            mask_embedding = mask_embedding.permute(0, 2, 3, 1).reshape(B, S, patch_h * patch_w, -1)

        masked_embeddings_list = []
        for layer_idx in self.intermediate_layer_idx:
            if self.cfg.direct_patch_mask == True:
                x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:] * patch_mask.unsqueeze(-1)
            else:
                x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            if mask_embedding is not None:
                x = x + mask_embedding

            # patch_mask = patch_mask if apply_mask is None else patch_mask * apply_mask[:, None, None]  # apply batch-level masking
            # mask_embedding = self.mask_encoder(patch_mask.view(B*S, 1, patch_h * 4, patch_w * 4))
            # mask_embedding:  torch.Size([50, 2048, 37, 37])                                                         
            # x:  torch.Size([10, 5, 1369, 2048]) 
            # mask_embedding = mask_embedding.permute(0, 2, 3, 1).reshape(B, S, patch_h * patch_w, -1)  # (B*S, patch_h, patch_w, embed_dim)
            # x = fuse_net(x, mask_embedding)
            masked_embeddings_list.append(x)

        if self.cfg.stage == "pretrain" and self.cfg.enable_densepose and self.densepose_head is not None:
            dp_map, dp_map_conf = self.densepose_head(masked_embeddings_list, images, patch_start_idx=0)
            predictions["densepose_maps_variant_list"] = dp_map
            predictions["densepose_maps_conf_variant_list"] = dp_map_conf
        if self.cfg.enable_smplx:
            B, S, C, H, W = images.shape
            images_hmr = images.reshape(-1, C, H, W).permute(0, 2, 3, 1)
            normalization = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            images_resized = []
            for i in range(images_hmr.shape[0]):
                images_resized.append(pad_image((images_hmr[i] * 255).cpu().numpy().astype(np.uint8), 896, None))

            images_interpolate = torch.from_numpy(np.array(images_resized)).to(images.device).float().permute(0, 3, 1, 2) / 255.0
            images_interpolate_normalized = normalization(images_interpolate)
            if self.cfg.smplx_cfg.enable_phmr_encoder:
                image_embeddings = self.image_encoder(images_interpolate_normalized) # torch.Size([B*S, 2048, 64, 64])
                # cam_int_b = self.cam_int.expand(B*S, -1, -1).to(image_embeddings.device)
                cam_int_b = pred_intrinsics.reshape(B*S, 3, 3)
                image_embeddings = self.cam_encoder(image_embeddings, cam_int_b)
            else:
                image_embeddings = None
            
            sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(boxes=None, masks=masks.reshape(-1, *masks.shape[2:]))
            img_pe = self.prompt_encoder.get_dense_pe()

            geometry_embeddings_list = []
            
            for i, layer_idx in enumerate(self.intermediate_layer_idx):
                geometry_embeddings_list.append(self.geometry_injector(masked_embeddings_list[i].reshape(B*S, patch_h, patch_w, -1)))
            geometry_embeddings_list = geometry_embeddings_list[::-1]
            smplx_params, scale = self.smpl_decoder(
                batch["intrinsics"].reshape(B*S, 3, 3).to(image_embeddings.device),
                geometry_embeddings_list, 
                image_embeddings, 
                img_pe, 
                sparse_prompt_embeddings, 
                dense_prompt_embeddings, 
                crossperson=False
            )
            smplx_params = smplx_params.reshape(B, S, -1)
            scale = scale.reshape(B, S, -1)
            predictions["smplx_params"] = smplx_params
            predictions["scale"] = scale
        
        return predictions
    
    def inference(self, batch, use_gt_intri=False):
        images = batch["images"]
        human_masks = self._extract_inference_masks(batch, images)
        masks = human_masks * 255.0
        aggregated_tokens_list, patch_start_idx = self.aggregator(images)
        B, S = images.shape[:2]

        predictions = dict()

        pose_enc_list = self.camera_head(aggregated_tokens_list)
        predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
        predictions["pose_enc_list"] = pose_enc_list
        image_hw = images.shape[-2:]
        pred_extrinsics, pred_intrinsics = pose_encoding_to_extri_intri(pose_enc_list[-1], image_size_hw=image_hw, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True)

        B, S, C, H, W = images.shape
        masks = (255 - masks.to(images.device)) / 255.0

        patch_h, patch_w = images.shape[-2] // self.aggregator.patch_size, images.shape[-1] // self.aggregator.patch_size
        patch_mask = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h, patch_w), mode="nearest")
        patch_mask = patch_mask.view(B, S, patch_h * patch_w)

        mask_embedding = None
        if self.enable_vggt_mask_encoder:
            mask_encoder_input = F.interpolate(human_masks.view(B * S, 1, H, W), size=(patch_h * 4, patch_w * 4), mode="nearest")
            mask_embedding = self.mask_encoder(mask_encoder_input)
            mask_embedding = mask_embedding.permute(0, 2, 3, 1).reshape(B, S, patch_h * patch_w, -1)

        masked_embeddings_list = []
        for layer_idx in self.intermediate_layer_idx:
            if self.cfg.direct_patch_mask == True and layer_idx in self.cfg.direct_patch_mask_layer:
                aggregated_tokens_list[layer_idx][:, :, patch_start_idx:] *= 0.0
                # patch_mask.unsqueeze(-1)
                x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
                # x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:] * patch_mask.unsqueeze(-1)
            else:
                x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]

            if mask_embedding is not None:
                x = x + mask_embedding

            masked_embeddings_list.append(x)

        if self.cfg.enable_densepose and self.densepose_head is not None:
            dp_map, dp_map_conf = self.densepose_head(masked_embeddings_list, images, patch_start_idx=0)
            predictions["densepose_maps_variant_list"] = dp_map
            predictions["densepose_maps_conf_variant_list"] = dp_map_conf

        pointmaps_variant, pointmaps_variant_conf = self.point_head(
            aggregated_tokens_list, images, patch_start_idx
        )
        predictions["pointmaps_variant"] = pointmaps_variant
        predictions["pointmaps_variant_conf"] = pointmaps_variant_conf

        if self.cfg.enable_smplx:
            B, S, C, H, W = images.shape
            images_hmr = images.reshape(-1, C, H, W).permute(0, 2, 3, 1)
            normalization = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            images_resized = []
            for i in range(images_hmr.shape[0]):
                images_resized.append(pad_image((images_hmr[i] * 255).cpu().numpy().astype(np.uint8), 896, None))

            images_interpolate = torch.from_numpy(np.array(images_resized)).to(images.device).float().permute(0, 3, 1, 2) / 255.0
            images_interpolate_normalized = normalization(images_interpolate)
            if self.cfg.smplx_cfg.enable_phmr_encoder:
                image_embeddings = self.image_encoder(images_interpolate_normalized) # torch.Size([B*S, 2048, 64, 64])
                # cam_int_b = self.cam_int.expand(B*S, -1, -1).to(image_embeddings.device)
                cam_int_b = pred_intrinsics.reshape(B*S, 3, 3)
                image_embeddings = self.cam_encoder(image_embeddings, cam_int_b)
            else:
                image_embeddings = None
            
            sparse_prompt_embeddings, dense_prompt_embeddings = self.prompt_encoder(boxes=None, masks=masks.reshape(-1, *masks.shape[2:]))
            img_pe = self.prompt_encoder.get_dense_pe()

            geometry_embeddings_list = []
            
            for i, layer_idx in enumerate(self.intermediate_layer_idx):
                geometry_embeddings_list.append(self.geometry_injector(masked_embeddings_list[i].reshape(B*S, patch_h, patch_w, -1)))
            geometry_embeddings_list = geometry_embeddings_list[::-1]
            smplx_params, scale = self.smpl_decoder(
                pred_intrinsics.reshape(B*S, 3, 3), 
                geometry_embeddings_list, 
                image_embeddings, 
                img_pe, 
                sparse_prompt_embeddings, 
                dense_prompt_embeddings, 
                crossperson=False, 
                save_attn=True
            )
            smplx_params = smplx_params.reshape(B, S, -1)
            scale = scale.reshape(B, S, -1)
            predictions["smplx_params"] = smplx_params
            predictions["scale"] = scale

        return predictions
    
    def filter_by_list(self, ckpt, include_list=None, exclude_list=None):
        if include_list is not None:
            ckpt = {k: v for k, v in ckpt.items() if any([inc in k for inc in include_list])}
        if exclude_list is not None:
            ckpt = {k: v for k, v in ckpt.items() if not any([exc in k for exc in exclude_list])}
        return ckpt
    
    def merge_with_overwrite(self, ckpt1, ckpt2):
        # ckpt1 and ckpt2 are dicts of state_dicts, merge with ckpt2 overwriting ckpt1
        merged_ckpt = {**ckpt1, **ckpt2}
        return merged_ckpt

    def load_state_dict(self, ckpt, **kw):
        if self.enable_smplx:
            densepose_pretrained_ckpt_path = self.cfg.densepose_pretrain_ckpt_path
            weight = torch.load(densepose_pretrained_ckpt_path, map_location='cuda', weights_only=True)
            ckpt_head = self.filter_by_list(weight["model"], ["point_head", "depth_head", "densepose_head"])
            # merge without overwriting
            ckpt = self.merge_with_overwrite(ckpt,ckpt_head)

            phmr_pretrained_ckpt_path = self.cfg.smplx_cfg.PHMR_PRETRAINED_CKPT_PATH

            weight = torch.load(phmr_pretrained_ckpt_path, map_location='cuda', weights_only=True)
            ckpt_phmr = weight['state_dict']
            # model = model.load_state_dict(weight['state_dict'], strict=False)
            ckpt_phmr = {k: v for k, v in ckpt_phmr.items() if k not in ckpt}
            # merge without overwriting
            ckpt = self.merge_with_overwrite(ckpt_phmr, ckpt)

        exclude = ["track_head"]
        # "smpl_decoder"
        # don't load these VGGT heads as not needed
        ckpt = {k:v for k, v in ckpt.items() if k.split('.')[0] not in exclude}
        ckpt = {k:v for k, v in ckpt.items() if len(k.split('.')) > 1 and k.split('.')[1] != "clip_encoder"}
        
        if self.cfg.stage == "finetune" and self.mode == "training":
            new_ckpt = {}
            for k, v in ckpt.items():
                if k.startswith("point_head"):
                    new_k = k.replace("point_head", "point_mask_head")
                    new_ckpt[new_k] = v
                elif k.startswith("depth_head"):
                    new_k = k.replace("depth_head", "depth_mask_head")
                    new_ckpt[new_k] = v
                elif k.startswith("densepose_head") and self.cfg.enable_densepose:
                    new_k = k.replace("densepose_head", "densepose_mask_head")
                    new_ckpt[new_k] = v
                else:
                    new_ckpt[k] = v
            ckpt = new_ckpt

        model = super().load_state_dict(ckpt, **kw)

        return model