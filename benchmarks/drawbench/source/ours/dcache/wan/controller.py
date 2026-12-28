"""Causal branch-separated Wan residual caching and sparse-query calibration."""

import torch
import torch.nn.functional as F
from .correction import affine_direction, state_correction
from ..scheduler import RiskScheduler, sample_input, progress_increment


def sdpa(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    assert window_size == (-1, -1) and q_lens is None
    out_dtype = q.dtype
    mask = None
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        mask = (torch.arange(k.shape[1], device=k.device)[None, :] < k_lens[:, None])[
            :, None, None, :
        ]
    q, k, v = [z.transpose(1, 2).to(dtype) for z in (q, k, v)]
    if q_scale is not None:
        q = q * q_scale
    return (
        F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
        .transpose(1, 2)
        .contiguous()
        .to(out_dtype)
    )


def compose(x, parts, e):
    # Preserve native three additions, with current time modulation.
    return ((x + parts["A"] * e[2]) + parts["C"]) + parts["M"] * e[5]


def profile(block, x, e, seq_lens, grid_sizes, freqs, context, context_lens, idx):
    from wan.modules.model import rope_apply

    z = block.norm1(x).float() * (1 + e[1]) + e[0]
    a = block.self_attn
    b, s = z.shape[:2]
    # Full Q projection/rotary is retained for exact native token coordinates;
    # only selected queries execute the quadratic attention operation.
    q = rope_apply(
        a.norm_q(a.q(z)).view(b, s, a.num_heads, a.head_dim), grid_sizes, freqs
    )[:, idx]
    k = rope_apply(
        a.norm_k(a.k(z)).view(b, s, a.num_heads, a.head_dim), grid_sizes, freqs
    )
    v = a.v(z).view(b, s, a.num_heads, a.head_dim)
    A = a.o(sdpa(q, k, v, k_lens=seq_lens).flatten(2))
    h = x[:, idx] + A * e[2]
    C = block.cross_attn(block.norm3(h), context, context_lens)
    h = h + C
    M = block.ffn(block.norm2(h).float() * (1 + e[4]) + e[3])
    return h + M * e[5]


class Control:
    def __init__(self, model):
        self.model = model
        self.handles = [
            model.register_forward_pre_hook(self.pre, with_kwargs=True),
            model.register_forward_hook(self.post),
        ]
        self.originals = []
        self.reset("dense")
        for i, block in enumerate(model.blocks):
            orig = block.forward
            self.originals.append(orig)

            def wrapped(
                x,
                e,
                seq_lens,
                grid_sizes,
                freqs,
                context,
                context_lens,
                _i=i,
                _b=block,
                _orig=orig,
            ):
                if self.mode == "dense" or _i in (0, len(self.model.blocks) - 1):
                    return _orig(
                        x, e, seq_lens, grid_sizes, freqs, context, context_lens
                    )
                key = (_i, self.branch)
                real_compute = (
                    self.step in self.full
                    if self.scheduler is None
                    else _i in self.decision["computed_blocks"]
                )
                if real_compute:
                    parts = {}
                    hs = []
                    for name, module in [
                        ("A", _b.self_attn),
                        ("C", _b.cross_attn),
                        ("M", _b.ffn),
                    ]:
                        hs.append(
                            module.register_forward_hook(
                                lambda m, a, o, n=name: parts.__setitem__(n, o.detach())
                            )
                        )
                    try:
                        out = _orig(
                            x, e, seq_lens, grid_sizes, freqs, context, context_lens
                        )
                    finally:
                        for h in hs:
                            h.remove()
                    if self.scheduler is not None:
                        error = None
                        if key in self.hist:
                            old = self.hist[key][-1]
                            idx_obs = torch.linspace(
                                0, x.shape[1] - 1, 64, device=x.device
                            ).long()
                            gates = (_b.modulation + e).chunk(6, dim=1)
                            oldparts = {
                                n: v[:, idx_obs] for n, v in old["parts"].items()
                            }
                            predicted = compose(x[:, idx_obs], oldparts, gates)
                            error = float(
                                (out[:, idx_obs].float() - predicted.float())
                                .square()
                                .mean()
                                .sqrt()
                                / out[:, idx_obs]
                                .float()
                                .square()
                                .mean()
                                .sqrt()
                                .clamp_min(1e-8)
                            )
                        prior = self.pending_errors.get(_i)
                        self.pending_errors[_i] = (
                            error
                            if prior is None
                            else max(prior, error)
                            if error is not None
                            else prior
                        )
                    if (
                        self.scheduler is not None
                        and self.coherent_anchors
                        and not self.decision["full"]
                    ):
                        return out
                    ent = {"t": self.t, "parts": parts}
                    if _i in self.targets and self.mode == "front10_state":
                        ent["input"] = x.detach()
                    history = self.hist.setdefault(key, [])
                    history.append(ent)
                    del history[
                        : -(
                            2
                            if _i in self.targets
                            and self.mode in ("front10_fix", "front10_signed")
                            else 1
                        )
                    ]
                    return out
                g = (_b.modulation + e).chunk(6, dim=1)
                hist = self.hist[key]
                last = hist[-1]
                out = compose(x, last["parts"], g)
                if (
                    self.mode
                    in (
                        "front10_fix",
                        "front10_mean",
                        "front10_signed",
                        "front10_state",
                    )
                    and _i in self.targets
                ):
                    if self.idx is None:
                        gen = torch.Generator().manual_seed(42)
                        self.idx = (
                            torch.randperm(x.shape[1], generator=gen)[:64]
                            .sort()
                            .values.to(x.device)
                        )
                    truth = profile(
                        _b,
                        x,
                        g,
                        seq_lens,
                        grid_sizes,
                        freqs,
                        context,
                        context_lens,
                        self.idx,
                    )
                    y = (truth - out[:, self.idx]).float()
                    details = {}
                    if self.mode == "front10_mean":
                        correction = y.mean(1, keepdim=True).expand_as(out)
                    elif self.mode == "front10_state":
                        if self.projection is None:
                            gen = torch.Generator().manual_seed(42)
                            self.projection = (
                                torch.randint(
                                    0, 2, (x.shape[-1], 8), generator=gen
                                ).float()
                                * 2
                                - 1
                            ).to(x.device) / x.shape[-1] ** 0.5
                        correction, details = state_correction(
                            x.float() - last["input"].float(),
                            y,
                            self.idx,
                            self.projection,
                        )
                    else:
                        assert len(hist) == 2 and hist[-1]["t"] != hist[-2]["t"]
                        previous = hist[-2]
                        q = (
                            (
                                last["parts"]["A"].float()
                                - previous["parts"]["A"].float()
                            )
                            * g[2]
                            + last["parts"]["C"].float()
                            - previous["parts"]["C"].float()
                            + (
                                last["parts"]["M"].float()
                                - previous["parts"]["M"].float()
                            )
                            * g[5]
                        )
                        q *= (self.t - last["t"]) / (last["t"] - previous["t"])
                        correction, alpha = affine_direction(
                            q, y, self.idx, nonnegative=self.mode == "front10_fix"
                        )
                        details["alpha"] = float(alpha)
                    self.records.append(
                        {
                            "step": self.step,
                            "branch": self.branch,
                            "block": _i,
                            "profile_before_mse": float(y.square().mean()),
                            "profile_after_mse": float(
                                (y - correction[:, self.idx]).square().mean()
                            ),
                            **details,
                        }
                    )
                    out = out + correction
                return out

            block.forward = wrapped

    def reset(
        self,
        mode,
        full=None,
        scheduler_threshold=None,
        coherent_anchors=False,
        global_quantile=0.5,
    ):
        multi = mode in ("front10_mean4", "front10_signed4", "front10_state4")
        self.targets = {6, 12, 18, 24} if multi else {12}
        self.mode = mode[:-1] if multi else mode
        self.full = set(full or [0, 1, 2, 3, 4, 10, 19])
        self.scheduler = (
            RiskScheduler(
                len(self.model.blocks),
                20,
                scheduler_threshold,
                global_quantile=global_quantile,
            )
            if scheduler_threshold is not None
            else None
        )
        self.coherent_anchors = coherent_anchors
        self.scheduler_input = None
        self.pending_errors = {}
        self.decision = None
        self.call = 0
        self.hist = {}
        self.idx = None
        self.projection = None
        self.records = []
        self.timesteps = []

    def pre(self, module, args, kwargs):
        self.step, self.branch = divmod(self.call, 2)
        self.t = float(kwargs["t"][0])
        if self.scheduler is not None and self.branch == 0:
            latent = args[0][0] if args else kwargs["x"][0]
            sample = sample_input(latent)
            motion = progress_increment(sample, self.scheduler_input, 20)
            self.scheduler_input = sample
            self.decision = self.scheduler.decide(self.step, motion)
            self.pending_errors = {}
        self.timesteps.append(
            {"call": self.call, "step": self.step, "branch": self.branch, "t": self.t}
        )

    def post(self, module, args, out):
        if self.scheduler is not None and self.branch == 1:
            for layer, error in self.pending_errors.items():
                self.scheduler.observe(
                    layer,
                    error,
                    refresh_anchor=not self.coherent_anchors or self.decision["full"],
                )
            self.decision["observed_errors"] = dict(self.pending_errors)
        self.call += 1

    def close(self):
        for h in self.handles:
            h.remove()
        for b, orig in zip(self.model.blocks, self.originals):
            b.forward = orig
        self.hist.clear()
