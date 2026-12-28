"""Native Hunyuan front residual adapter; shared gate and cache correction unchanged."""

import inspect
import torch
from ..general.modulation import residual_sum


class BlockCall:
    def __init__(self, block, original, args, kwargs, layer):
        self.block, self.original, self.args, self.kwargs = (
            block,
            original,
            args,
            kwargs,
        )
        kw = inspect.signature(original).bind(*args, **kwargs).arguments
        self.h = kw["img"]
        self.vec = kw["vec"]
        self.g = block.img_mod(self.vec).chunk(6, dim=-1)

    def native(self):
        parts = {}
        handles = [
            module.register_forward_hook(
                lambda m, a, v, n=name: parts.__setitem__(n, v)
            )
            for name, module in [
                ("A", self.block.img_attn_proj),
                ("M", self.block.img_mlp),
            ]
        ]
        try:
            return self.original(*self.args, **self.kwargs), parts
        finally:
            for handle in handles:
                handle.remove()

    def sample(self, parts, ids):
        return {k: v[:, ids.to(v.device)].clone() for k, v in parts.items()}

    def residual(self, parts, ids, sampled=False):
        p = parts if sampled else self.sample(parts, ids)
        return residual_sum(
            [
                (p["A"].to(self.h.device), self.g[2].unsqueeze(1)),
                (p["M"].to(self.h.device), self.g[5].unsqueeze(1)),
            ]
        )


class Interface:
    devices = 2
    storage = "cuda:1"
    calls = 20

    def __init__(self, pipe):
        self.model = pipe.transformer
        self.blocks = list(self.model.double_blocks) + list(self.model.single_blocks)

    def conditions(self, kw, call):
        return call, 0, float(kw["t"][0]) / 1000.0

    def tokens(self, h):
        return torch.arange(h.shape[1], device=h.device)
