"""FLUX dual/single streams retain native addition order and text updates."""

import torch
from .profile import gates, capture_native
from ..general.modulation import gated_add, residual_sum


class BlockCall:
    def __init__(self, block, original, args, kwargs, layer):
        self.block, self.original = block, original
        assert not args
        kw = kwargs.copy()
        self.h = kw.pop("hidden_states")
        self.text = kw.pop("encoder_hidden_states")
        self.temb = kw.pop("temb")
        self.rope = kw.pop("image_rotary_emb", None)
        self.kwargs = kw
        self.single = hasattr(block, "proj_mlp")
        self.g = gates(block, self.temb, self.single)

    def native(self):
        return capture_native(
            self.block,
            self.original,
            self.h,
            self.text,
            self.temb,
            self.rope,
            self.kwargs,
            self.single,
        )

    def sample(self, parts, ids):
        if self.single:
            return {"U": parts["U"][:, ids + self.text.shape[1]].clone()}
        return {k: parts[k][:, ids].clone() for k in ("A", "M")}

    def residual(self, parts, ids, sampled=False):
        parts = parts if sampled else self.sample(parts, ids)
        if self.single:
            return residual_sum([(parts["U"], self.g[0])])
        return residual_sum([(parts["A"], self.g[0]), (parts["M"], self.g[1])])

    def compose(self, parts):
        if self.single:
            out = gated_add(
                torch.cat([self.text, self.h], 1), [(parts["U"], self.g[0])]
            )
            return out[:, : self.text.shape[1]], out[:, self.text.shape[1] :]
        return (
            gated_add(self.text, [(parts["C"], self.g[2]), (parts["CM"], self.g[3])]),
            gated_add(self.h, [(parts["A"], self.g[0]), (parts["M"], self.g[1])]),
        )

    def image(self, out):
        return out[1]

    def replace(self, out, image):
        return out[0], image
