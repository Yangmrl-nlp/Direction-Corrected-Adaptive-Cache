"""Native H3 plumbing for the shared general-branch controller."""

from ..general.modulation import gated_add, residual_sum


class BlockCall:
    def __init__(self, block, original, args, kwargs, layer):
        self.block, self.original, self.args, self.kwargs = (
            block,
            original,
            args,
            kwargs,
        )
        self.h, self.temb, self.idx, self.rope = args[:4]
        self.g = block.adaln_proj(self.temb)

    def native(self):
        parts = {}
        handles = [
            module.register_forward_hook(
                lambda m, a, v, n=name: parts.__setitem__(n, v)
            )
            for name, module in [("A", self.block.attn), ("M", self.block.ff)]
        ]
        try:
            return self.original(*self.args, **self.kwargs), parts
        finally:
            for h in handles:
                h.remove()

    def sample(self, parts, ids):
        return {k: v[:, ids.to(v.device)].clone() for k, v in parts.items()}

    def residual(self, parts, ids, sampled=False):
        ii = self.idx[ids]
        p = parts if sampled else self.sample(parts, ids)
        return residual_sum(
            [
                (p["A"].to(self.h.device), self.g[2].index_select(0, ii)),
                (p["M"].to(self.h.device), self.g[5].index_select(0, ii)),
            ]
        )

    def compose(self, parts):
        a, m = (parts[k].to(self.h.device) for k in ("A", "M"))
        return gated_add(
            self.h,
            [
                (a, self.g[2].index_select(0, self.idx)),
                (m, self.g[5].index_select(0, self.idx)),
            ],
        )

    def image(self, out):
        return out

    def replace(self, out, image):
        return image
