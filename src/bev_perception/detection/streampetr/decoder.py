"""The StreamPETR decoder (official: PETRTemporalTransformer, PETRTemporalDecoderLayer,
mmcv MultiheadAttention for self-attention, PETRMultiheadFlashAttention for cross-attention,
mmcv FFN). Batch-first here; the official code is sequence-first, which changes no number.

Per layer, post-norm (operation_order: self_attn, norm, cross_attn, norm, ffn, norm):

  q = norm0(q + SelfAttn(query=q + q_pos, key=[q; mem] + [q_pos; mem_pos], value=[q; mem]))
  q = norm1(q + CrossAttn(query=q + q_pos, key=img + img_pos, value=img))
  q = norm2(q + FFN(q))

The official decoder returns post_norm(q) after every layer, for the training losses;
inference reads only the last, so only that one is computed.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    """Multi-head attention with packed q/k/v projections (the checkpoint's in_proj layout).

    Inputs: query (B, Lq, C), key and value (B, Lk, C). Output: (B, Lq, C), without the
    residual. Softmax scale 1/sqrt(C / heads), as torch's and flash-attn's default."""

    def __init__(self, embed_dims: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dims, embed_dims))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dims))
        self.out_proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, query, key, value) -> torch.Tensor:
        w_q, w_k, w_v = self.in_proj_weight.chunk(3)
        b_q, b_k, b_v = self.in_proj_bias.chunk(3)
        batch, length, channels = query.shape
        heads = self.num_heads

        def split(x):  # (B, L, C) -> (B, heads, L, C / heads)
            return x.view(batch, -1, heads, channels // heads).transpose(1, 2)

        q = split(F.linear(query, w_q, b_q))
        k = split(F.linear(key, w_k, b_k))
        v = split(F.linear(value, w_v, b_v))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(batch, length, channels))


class DecoderLayer(nn.Module):
    def __init__(self, embed_dims: int, num_heads: int, ffn_dims: int):
        super().__init__()
        self.self_attn = Attention(embed_dims, num_heads)
        self.cross_attn = Attention(embed_dims, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_dims), nn.ReLU(), nn.Linear(ffn_dims, embed_dims)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(embed_dims) for _ in range(3))

    def forward(self, query, query_pos, image, image_pos, temp_memory, temp_pos):
        """Inputs: query, query_pos (B, Q, C); image, image_pos (B, T, C) tokens of all
        cameras; temp_memory, temp_pos (B, M, C) memory entries not used as queries.
        Output: query (B, Q, C)."""
        key = torch.cat([query, temp_memory], dim=1)
        key_pos = torch.cat([query_pos, temp_pos], dim=1)
        query = self.norms[0](query + self.self_attn(query + query_pos, key + key_pos, key))
        query = self.norms[1](query + self.cross_attn(query + query_pos, image + image_pos, image))
        return self.norms[2](query + self.ffn(query))


class Decoder(nn.Module):
    """Goal: refine the queries against the image tokens and the memory.

    Inputs: as DecoderLayer.forward. Output: post_norm(query) after the last layer,
    (B, Q, C), NaNs replaced by 0 (as the official head does after the decoder)."""

    def __init__(self, embed_dims: int, num_heads: int, ffn_dims: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            DecoderLayer(embed_dims, num_heads, ffn_dims) for _ in range(num_layers)
        )
        self.post_norm = nn.LayerNorm(embed_dims)

    def forward(self, query, query_pos, image, image_pos, temp_memory, temp_pos) -> torch.Tensor:
        for layer in self.layers:
            query = layer(query, query_pos, image, image_pos, temp_memory, temp_pos)
        return torch.nan_to_num(self.post_norm(query))
