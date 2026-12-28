"""Wan CFG/time plumbing and native three-branch sampled pre-add residual."""

import torch
from .general_adapter import BlockCall as BaseCall
from .attention import sdpa


class BlockCall(BaseCall):
    def sparse(self, ids):
        from wan.modules.model import rope_apply

        names = ("x", "e", "seq_lens", "grid_sizes", "freqs", "context", "context_lens")
        kw = dict(zip(names, self.args))
        kw.update(self.kwargs)
        block, x, e = self.block, self.h, self.g
        z = block.norm1(x).float() * (1 + e[1]) + e[0]
        attn = block.self_attn
        b, n = z.shape[:2]
        q = rope_apply(
            attn.norm_q(attn.q(z)).view(b, n, attn.num_heads, attn.head_dim),
            kw["grid_sizes"],
            kw["freqs"],
        )[:, ids]
        k = rope_apply(
            attn.norm_k(attn.k(z)).view(b, n, attn.num_heads, attn.head_dim),
            kw["grid_sizes"],
            kw["freqs"],
        )
        v = attn.v(z).view(b, n, attn.num_heads, attn.head_dim)
        a = attn.o(sdpa(q, k, v, k_lens=kw["seq_lens"]).flatten(2))
        h = x[:, ids] + a * e[2]
        c = block.cross_attn(block.norm3(h), kw["context"], kw["context_lens"])
        h = h + c
        m = block.ffn(block.norm2(h).float() * (1 + e[4]) + e[3])
        return (
            h + m * e[5],
            a.float() * e[2].float() + c.float() + m.float() * e[5].float(),
        )


class Interface:
    devices = 1
    storage = "cuda:0"
    calls = 20

    def __init__(self, pipe):
        self.model = pipe.model
        self.blocks = list(self.model.blocks)

    def conditions(self, kw, call):
        step, branch = divmod(call, 2)
        return step, branch, float(kw["t"][0]) / 1000.0

    def tokens(self, h):
        return torch.arange(h.shape[1], device=h.device)
