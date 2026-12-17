"""flash_attn_unpadded_kvpacked_func with plain torch (see __init__.py)."""

import math

import torch


def flash_attn_unpadded_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    softmax_scale=None,
    causal=False,
):
    """q: (total_q, H, D); kv: (total_k, 2, H, D); sequences delimited by cu_seqlens.
    Returns (total_q, H, D). No dropout (inference), no causal mask (StreamPETR uses none)."""
    assert not causal and dropout_p == 0.0
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    out = torch.empty_like(q)
    for b in range(len(cu_seqlens_q) - 1):
        qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        ks, ke = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
        qb = q[qs:qe].transpose(0, 1)  # (H, Lq, D)
        kb, vb = kv[ks:ke, 0].transpose(0, 1), kv[ks:ke, 1].transpose(0, 1)
        weights = torch.softmax((qb @ kb.transpose(1, 2)) * scale, dim=-1)
        out[qs:qe] = (weights @ vb).transpose(0, 1)
    return out
