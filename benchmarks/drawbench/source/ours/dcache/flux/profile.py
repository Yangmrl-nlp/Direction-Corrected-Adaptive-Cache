"""Exact sparse-query native FLUX residuals; full image/text K/V are retained."""

import torch
from diffusers.models.transformers.transformer_flux import (
    apply_rotary_emb,
    dispatch_attention_fn,
)


def modulation(norm, temb):
    return norm.linear(norm.silu(temb)).chunk(6 if hasattr(norm, "emb") else 3, dim=1)


def gates(block, temb, single=False):
    if single:
        return (modulation(block.norm, temb)[2][:, None],)
    g = modulation(block.norm1, temb)
    c = modulation(block.norm1_context, temb)
    return (g[2][:, None], g[5][:, None], c[2][:, None], c[5][:, None])


def attention_selected(attn, z, ztxt, selected, rope):
    # Selected are image indices for dual stream, joint indices for single stream.
    q = attn.to_q(z[:, selected]).unflatten(-1, (-1, attn.head_dim))
    k = attn.to_k(z).unflatten(-1, (-1, attn.head_dim))
    v = attn.to_v(z).unflatten(-1, (-1, attn.head_dim))
    q, k = attn.norm_q(q), attn.norm_k(k)
    q_indices = selected
    if ztxt is not None:
        ck = attn.norm_added_k(attn.add_k_proj(ztxt).unflatten(-1, (-1, attn.head_dim)))
        cv = attn.add_v_proj(ztxt).unflatten(-1, (-1, attn.head_dim))
        k, v = torch.cat([ck, k], 1), torch.cat([cv, v], 1)
        q_indices = selected + ztxt.shape[1]
    if rope is not None:
        q = apply_rotary_emb(q, tuple(r[q_indices] for r in rope), sequence_dim=1)
        k = apply_rotary_emb(k, rope, sequence_dim=1)
    value = dispatch_attention_fn(
        q,
        k,
        v,
        attn_mask=None,
        backend=attn.processor._attention_backend,
        parallel_config=attn.processor._parallel_config,
    )
    return value.flatten(2, 3).to(q.dtype)


@torch.inference_mode()
def sparse_residual(block, h, text, temb, rope, selected, single=False):
    if single:
        joint = torch.cat([text, h], 1)
        z, gate = block.norm(joint, emb=temb)
        qidx = selected + text.shape[1]
        att = attention_selected(block.attn, z, None, qidx, rope)
        mlp = block.act_mlp(block.proj_mlp(z[:, qidx]))
        u = block.proj_out(torch.cat([att, mlp], 2))
        preadd = gate[:, None].float() * u.float()
        return h[:, selected] + gate[:, None] * u, preadd
    z, ga, shift, scale, gm = block.norm1(h, emb=temb)
    ztxt = block.norm1_context(text, emb=temb)[0]
    att = attention_selected(block.attn, z, ztxt, selected, rope)
    att = block.attn.to_out[1](block.attn.to_out[0](att.contiguous()))
    after = h[:, selected] + ga[:, None] * att
    zz = block.norm2(after) * (1 + scale[:, None]) + shift[:, None]
    mlp = block.ff(zz)
    preadd = ga[:, None].float() * att.float() + gm[:, None].float() * mlp.float()
    return after + gm[:, None] * mlp, preadd


def capture_native(block, original, h, text, temb, rope, kwargs, single=False):
    parts = {}
    handles = []
    if single:
        handles.append(
            block.proj_out.register_forward_hook(lambda m, a, v: parts.update(U=v))
        )
    else:
        handles.append(
            block.attn.register_forward_hook(
                lambda m, a, v: parts.update(A=v[0], C=v[1])
            )
        )
        handles.append(
            block.ff.register_forward_hook(lambda m, a, v: parts.update(M=v))
        )
        handles.append(
            block.ff_context.register_forward_hook(lambda m, a, v: parts.update(CM=v))
        )
    try:
        out = original(
            hidden_states=h,
            encoder_hidden_states=text,
            temb=temb,
            image_rotary_emb=rope,
            **kwargs,
        )
    finally:
        for handle in handles:
            handle.remove()
    return out, parts


def preadd(parts, gs, text_len, single=False):
    if single:
        return gs[0].float() * parts["U"][:, text_len:].float()
    return gs[0].float() * parts["A"].float() + gs[1].float() * parts["M"].float()


def compose(h, text, parts, gs, single=False):
    if single:
        out = torch.cat([text, h], 1) + gs[0] * parts["U"]
        return out[:, : text.shape[1]], out[:, text.shape[1] :]
    return (
        (text + gs[2] * parts["C"]) + gs[3] * parts["CM"],
        (h + gs[0] * parts["A"]) + gs[1] * parts["M"],
    )
