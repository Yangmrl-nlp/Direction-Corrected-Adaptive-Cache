"""Native Qwen-Image-Edit block interface for DCA2 stack caching."""

import torch


class BlockCall:
    def __init__(self, block, original, args, kwargs, layer):
        self.block, self.original, self.args, self.kwargs = (
            block,
            original,
            args,
            kwargs,
        )
        self.layer = layer
        self.h = kwargs.get("hidden_states", args[0] if args else None)
        self.text = kwargs.get(
            "encoder_hidden_states", args[1] if len(args) > 1 else None
        )

    def native(self):
        out = self.original(*self.args, **self.kwargs)
        return out, {"R": out[1] - self.h}

    def sample(self, parts, ids):
        return {"R": parts["R"][:, ids.to(parts["R"].device)].detach().clone()}

    def residual(self, parts, ids, sampled=False):
        value = parts["R"] if sampled else self.sample(parts, ids)["R"]
        return value.float()

    def compose(self, parts):
        return self.text, self.h + parts["R"].to(self.h.device)

    def image(self, out):
        return out[1]

    def replace(self, out, image):
        return out[0], image


class Interface:
    devices = 1
    storage = "cuda:0"
    calls = 20

    def __init__(self, pipe):
        self.pipe = pipe
        self.model = pipe.transformer
        self.blocks = list(self.model.transformer_blocks)

    def conditions(self, kw, call):
        step, branch = divmod(call, 2)
        sigmas = getattr(self.pipe.scheduler, "sigmas", None)
        if sigmas is not None and step < len(sigmas):
            sigma = float(sigmas[step])
        else:
            timestep = kw.get("timestep")
            sigma = float(timestep.reshape(-1)[0]) / 1000.0
        return step, branch, sigma

    def tokens(self, h):
        return torch.arange(h.shape[1], device=h.device)
