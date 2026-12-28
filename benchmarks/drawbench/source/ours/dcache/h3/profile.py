"""Sparse-query H3 block evaluation. Full K/V are retained.

Adapted to the native diffusers MiniMax H3 forward operations; see THIRD_PARTY.md.
"""

import torch
from diffusers.models.transformers.transformer_minimax_h3 import (
    _apply_rotary_emb,
    dispatch_attention_fn,
)


@torch.inference_mode()
def sparse_parts(block, h, temb, idx, rope, selected):
    shift, scale, gate, shift2, scale2, gate2 = block.adaln_proj(temb)
    z = block.norm1(h)
    z = z * (1 + scale.index_select(0, idx)) + shift.index_select(0, idx)
    attn = block.attn
    if attn.fused_projections:
        q, k, v = attn.to_qkv(z).chunk(3, dim=-1)
        q = q[:, selected]
    else:
        q = attn.to_q(z[:, selected])
        k = attn.to_k(z)
        v = attn.to_v(z)
    q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
    k = attn.norm_k(k.unflatten(-1, (attn.heads, -1)))
    v = v.unflatten(-1, (attn.heads, -1))
    q = _apply_rotary_emb(
        q, tuple((x[selected] for x in rope))[0], tuple((x[selected] for x in rope))[1]
    )
    k = _apply_rotary_emb(k, *rope)
    out = dispatch_attention_fn(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        backend=attn.processor._attention_backend,
        parallel_config=attn.processor._parallel_config,
    )
    out = attn.to_out[1](attn.to_out[0](out.flatten(2, 3).type_as(q)))
    ii = idx[selected]
    selected_h = h[:, selected] + gate.index_select(0, ii) * out
    z = block.norm2(selected_h)
    z = z * (1 + scale2.index_select(0, ii)) + shift2.index_select(0, ii)
    ff = block.ff(z)
    return (
        selected_h + gate2.index_select(0, ii) * ff,
        {
            "A": gate.index_select(0, ii).float() * out.float(),
            "M": gate2.index_select(0, ii).float() * ff.float(),
        },
    )
