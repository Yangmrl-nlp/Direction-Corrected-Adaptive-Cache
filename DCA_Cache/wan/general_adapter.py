"""Wan maps SA, ungated cross attention and MLP into the same residual API."""

from ..general.modulation import gated_add, residual_sum


class BlockCall:
    def __init__(self, block, original, args, kwargs, layer):
        self.block, self.original, self.args, self.kwargs = (
            block,
            original,
            args,
            kwargs,
        )
        self.h = args[0] if args else kwargs["x"]
        e = args[1] if len(args) > 1 else kwargs["e"]
        self.g = (block.modulation + e).chunk(6, dim=1)

    def native(self):
        parts = {}
        handles = [
            module.register_forward_hook(
                lambda m, a, v, n=name: parts.__setitem__(n, v.detach())
            )
            for name, module in [
                ("A", self.block.self_attn),
                ("C", self.block.cross_attn),
                ("M", self.block.ffn),
            ]
        ]
        try:
            return self.original(*self.args, **self.kwargs), parts
        finally:
            for h in handles:
                h.remove()

    def sample(self, parts, ids):
        return {k: v[:, ids].clone() for k, v in parts.items()}

    def residual(self, parts, ids, sampled=False):
        p = parts if sampled else self.sample(parts, ids)
        return residual_sum([(p["A"], self.g[2]), (p["C"], None), (p["M"], self.g[5])])

    def compose(self, parts):
        return gated_add(
            self.h,
            [(parts["A"], self.g[2]), (parts["C"], None), (parts["M"], self.g[5])],
        )

    def image(self, out):
        return out

    def replace(self, out, image):
        return image
