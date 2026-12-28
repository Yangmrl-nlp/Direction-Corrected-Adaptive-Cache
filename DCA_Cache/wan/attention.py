"""Native SDPA wrapper used in the main Wan experiments."""

import torch
import torch.nn.functional as F


def sdpa(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    assert window_size == (-1, -1) and q_lens is None
    out_dtype = q.dtype
    mask = None
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        mask = (torch.arange(k.shape[1], device=k.device)[None, :] < k_lens[:, None])[
            :, None, None, :
        ]
    q, k, v = [z.transpose(1, 2).to(dtype) for z in (q, k, v)]
    if q_scale is not None:
        q = q * q_scale
    return (
        F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        .transpose(1, 2)
        .contiguous()
        .to(out_dtype)
    )
