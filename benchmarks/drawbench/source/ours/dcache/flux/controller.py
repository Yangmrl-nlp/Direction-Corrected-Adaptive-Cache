"""FLUX plumbing; decision and regression functions are reused without edits."""

import time
import torch
from ..front_observer import FrontObserver
from ..online_regression import (
    affine_direction,
    bounded_state_features,
    bounded_state_residual_correction,
)
from .profile import gates, preadd, compose, capture_native, sparse_residual


def compare(a, b):
    a, b = a.float(), b.float()
    return {
        "relative_l2": float((a - b).norm() / b.norm().clamp_min(1e-20)),
        "mse": float((a - b).square().mean()),
        "max_abs": float((a - b).abs().max()),
        "bitwise_equal": bool(torch.equal(a, b)),
    }


class Control:
    def __init__(self, pipe):
        self.pipe, self.model = pipe, pipe.transformer
        self.blocks = list(self.model.transformer_blocks) + list(
            self.model.single_transformer_blocks
        )
        self.dual_count = len(self.model.transformer_blocks)
        self.originals = [b.forward for b in self.blocks]
        self.model_original = self.model.forward
        self.active = False
        for layer, block in enumerate(self.blocks):

            def wrapped(
                hidden_states,
                encoder_hidden_states,
                temb,
                image_rotary_emb=None,
                _layer=layer,
                **kwargs,
            ):
                return self.block_forward(
                    _layer,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb,
                    kwargs,
                )

            block.forward = wrapped

        def forward(*args, **kwargs):
            if not self.active:
                return self.model_original(*args, **kwargs)
            if self.indices is None:
                h = kwargs["hidden_states"]
                assert h.shape[0] == 1 and h.shape[1] > 64
                gen = torch.Generator(device=h.device).manual_seed(42)
                order = torch.randperm(h.shape[1], device=h.device, generator=gen)
                self.indices = order[:64]
                self.order = torch.cat(
                    [
                        self.indices,
                        torch.arange(h.shape[1], device=h.device)[
                            ~torch.isin(
                                torch.arange(h.shape[1], device=h.device), self.indices
                            )
                        ],
                    ]
                )
                self.validation = order[64:576]
            self.sigma = float(self.pipe.scheduler.sigmas[self.step])
            self.full = self.mode in ("dense", "audit") or self.step in self.forced
            self.row = dict(
                step=self.step, sigma=self.sigma, full=self.full, profiles=[]
            )
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = self.model_original(*args, **kwargs)
            torch.cuda.synchronize()
            self.row.update(
                seconds=time.perf_counter() - start,
                full=self.full,
                computed_blocks=list(range(len(self.blocks)))
                if self.full
                else [0, len(self.blocks) - 1],
                cached_blocks=[] if self.full else list(range(1, len(self.blocks) - 1)),
            )
            self.rows.append(self.row)
            self.step += 1
            print(
                "STEP",
                self.mode,
                self.step,
                "full",
                self.full,
                "seconds",
                round(self.row["seconds"], 3),
                flush=True,
            )
            return out

        self.model.forward = forward

    def reset(
        self,
        mode,
        steps=20,
        threshold=None,
        correction=True,
        diagnostics=False,
        forced=None,
        target=None,
    ):
        self.active = True
        self.mode, self.step, self.steps = mode, 0, steps
        self.target = (
            target if target is not None else round(20 / 49 * (len(self.blocks) - 1))
        )
        self.forced = set(
            forced
            if forced is not None
            else [0, 1, 2, 3, 4, steps - 1]
            if mode.startswith("dynamic")
            else [0, 1, 2, 3, 4, 10, steps - 1]
        )
        self.correction, self.diagnostics = correction, diagnostics
        self.observer = FrontObserver(threshold)
        self.hist, self.rows, self.audit = {}, [], []
        self.indices = None

    def block_forward(self, layer, h, text, temb, rope, kwargs):
        original, block = self.originals[layer], self.blocks[layer]
        single = layer >= self.dual_count
        if not self.active or (self.mode == "dense"):
            return original(
                hidden_states=h,
                encoder_hidden_states=text,
                temb=temb,
                image_rotary_emb=rope,
                **kwargs,
            )
        if layer == len(self.blocks) - 1:
            return original(
                hidden_states=h,
                encoder_hidden_states=text,
                temb=temb,
                image_rotary_emb=rope,
                **kwargs,
            )
        gs = gates(block, temb, single)
        if layer == 0 or self.full:
            out, parts = capture_native(
                block, original, h, text, temb, rope, kwargs, single
            )
            if layer == 0:
                # FLUX first block is dual-stream: invoke H3's unmodified observer.
                signal = self.observer.observe(
                    self.step,
                    self.full,
                    parts["A"][:, self.indices],
                    parts["M"][:, self.indices],
                    gs[0],
                    gs[1],
                    out[1][:, self.indices],
                    influence=self.sigma,
                )
                self.row["front_signal"] = signal
                if signal["fired"]:
                    self.full = True
                return out
            if (
                self.mode == "audit"
                and self.step in (2, 10)
                and layer in (10, 18, 19, self.target)
            ):
                selected = torch.cat([self.indices, self.validation])
                sparse, r = sparse_residual(
                    block, h, text, temb, rope, selected, single
                )
                sparse64, r64 = sparse_residual(
                    block, h, text, temb, rope, self.indices, single
                )
                true_r = preadd(parts, gs, text.shape[1], single)[:, selected]
                recompose = compose(h, text, parts, gs, single)
                row = dict(
                    step=self.step,
                    block=layer,
                    single=single,
                    sparse_output=compare(sparse, out[1][:, selected]),
                    sparse_preadd=compare(r, true_r),
                    sparse64_output=compare(sparse64, out[1][:, self.indices]),
                    sparse64_preadd=compare(r64, true_r[:, :64]),
                    compose_image=compare(recompose[1], out[1]),
                    compose_text=compare(recompose[0], out[0]),
                )
                self.audit.append(row)
                assert row["sparse_output"]["relative_l2"] < 0.01, row
                assert row["sparse_preadd"]["relative_l2"] < 0.02, row
                assert row["sparse64_output"]["relative_l2"] < 0.01, row
                assert row["sparse64_preadd"]["relative_l2"] < 0.02, row
                assert (
                    row["compose_image"]["bitwise_equal"]
                    and row["compose_text"]["bitwise_equal"]
                ), row
            if self.mode == "audit":
                return out
            ent = dict(step=self.step, sigma=self.sigma, parts=parts)
            if layer == self.target:
                ent["input"] = h[:, self.order].clone()
            history = self.hist.setdefault(layer, [])
            history.append(ent)
            del history[: -(2 if layer == self.target else 1)]
            return out
        history = self.hist[layer]
        a = history[-1]
        assert a["step"] < self.step
        out_text, out = compose(h, text, a["parts"], gs, single)
        if layer != self.target or not self.correction:
            return out_text, out
        b = history[-2]
        assert b["step"] < a["step"] and a["sigma"] != b["sigma"]
        _, true = sparse_residual(block, h, text, temb, rope, self.indices, single)
        sa = preadd(a["parts"], gs, text.shape[1], single)[0, self.order]
        sb = preadd(b["parts"], gs, text.shape[1], single)[0, self.order]
        ratio = (self.sigma - a["sigma"]) / (a["sigma"] - b["sigma"])
        q = (sa - sb) * ratio
        y = true[0] - sa[:64]
        idx = torch.arange(64, device=h.device)
        correction, alpha = affine_direction(q[None], y[None], idx, nonnegative=True)
        correction = correction[0]
        features = bounded_state_features(h[0, self.order], a["input"][0], sa, q)
        correction, stats = bounded_state_residual_correction(correction, y, features)
        centered_q, centered_y = q[:64] - q[:64].mean(0), y - y.mean(0)

        def cosine(x, z):
            return float((x * z).sum() / (x.norm() * z.norm()).clamp_min(1e-20))

        stats.update(
            block=layer,
            alpha=float(alpha),
            ratio=ratio,
            raw_cosine=cosine(q[:64], y),
            centered_cosine=cosine(centered_q, centered_y),
            raw_alpha=float(
                (centered_q * centered_y).sum()
                / (1.01 * centered_q.square().sum().clamp_min(1e-20))
            ),
            profile_before_mse=float(y.square().mean()),
            profile_after_mse=float((y - correction[:64]).square().mean()),
        )
        if self.diagnostics:
            # Offline instrumentation only: never enters inference decisions/fits.
            _, truth = sparse_residual(
                block, h, text, temb, rope, self.validation, single
            )
            inverse = torch.empty_like(self.order)
            inverse[self.order] = torch.arange(len(self.order), device=h.device)
            valpos = inverse[self.validation]
            stats["heldout_before_mse"] = float((truth[0] - sa[valpos]).square().mean())
            stats["heldout_after_mse"] = float(
                (truth[0] - sa[valpos] - correction[valpos]).square().mean()
            )
        out[:, self.order] = (h[:, self.order].float() + (sa + correction)[None]).to(
            h.dtype
        )
        self.row["profiles"].append(stats)
        return out_text, out

    def close(self):
        self.active = False
        self.model.forward = self.model_original
        for b, orig in zip(self.blocks, self.originals):
            b.forward = orig
        self.hist = {}
