"""FLUX native streams and sparse current image-token observations."""

import torch
from .general_adapter import BlockCall as BaseCall
from .profile import sparse_residual


class BlockCall(BaseCall):
    def sparse(self, ids):
        return sparse_residual(
            self.block, self.h, self.text, self.temb, self.rope, ids, self.single
        )


class Interface:
    devices = 1
    storage = "cuda:0"
    calls = 20

    def __init__(self, pipe):
        self.pipe, self.model = pipe, pipe.transformer
        self.blocks = list(self.model.transformer_blocks) + list(
            self.model.single_transformer_blocks
        )

    def conditions(self, kw, call):
        return call, 0, float(self.pipe.scheduler.sigmas[call])

    def tokens(self, h):
        return torch.arange(h.shape[1], device=h.device)
