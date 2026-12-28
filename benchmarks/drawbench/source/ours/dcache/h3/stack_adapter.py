"""H3 native token/time and sparse-query interfaces; shared decisions unchanged."""

from .general_adapter import BlockCall as BaseCall
from .profile import sparse_parts


class BlockCall(BaseCall):
    def sparse(self, ids):
        out, parts = sparse_parts(
            self.block, self.h, self.temb, self.idx, self.rope, ids
        )
        return out, parts["A"] + parts["M"]


class Interface:
    devices = 2
    storage = "cuda:1"
    calls = 19

    def __init__(self, pipe):
        self.model = pipe.transformer
        self.blocks = list(self.model.transformer_blocks)

    def conditions(self, kw, call):
        self.video = kw["video_indices"]
        return call, 0, 1.0 - float(kw["timestep"][0])

    def tokens(self, h):
        return self.video.to(h.device)
