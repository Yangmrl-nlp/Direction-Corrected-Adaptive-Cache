"""Isolated correction research; frozen production controller stays untouched."""

import torch
import torch.nn.functional as F
import re
from .controller import Control, compare
from .profile import capture_native, gates, preadd, sparse_residual
from ..online_regression import (
    affine_direction,
    bounded_state_features,
    bounded_state_residual_correction,
)


def tangent(v, h):
    """Projection onto the channel-mean/scale quotient tangent at each token."""
    v, h = v.float(), h.float()
    z = h - h.mean(-1, keepdim=True)
    z = z / z.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    w = v - v.mean(-1, keepdim=True)
    return w - z * (w * z).sum(-1, keepdim=True)


def ln(h):
    return F.layer_norm(h.float(), (h.shape[-1],), eps=1e-6)


def fit_correction(h, anchor, sa, q, y, use_tangent=False):
    features = bounded_state_features(h, anchor, sa, q)
    output = h.float() + sa
    scale = (
        (output - output.mean(-1, keepdim=True))
        .square()
        .mean(-1, keepdim=True)
        .sqrt()
        .clamp_min(1e-6)
    )
    if use_tangent:
        qfit = tangent(q, output) / scale
        yfit = tangent(y, output[: len(y)]) / scale[: len(y)]
    else:
        qfit, yfit = q, y
    c, alpha = affine_direction(
        qfit[None], yfit[None], torch.arange(len(y), device=h.device), True
    )
    c, stats = bounded_state_residual_correction(c[0], yfit, features)
    if use_tangent:
        c = scale * tangent(c, output)
    stats.update(alpha=float(alpha), tangent=use_tangent)
    return c, stats


class ResearchControl(Control):
    def __init__(self, pipe):
        super().__init__(pipe)
        self.shadow = False
        self.shadow_states = {}
        self.outer_native = self.model.forward

        def outer(*args, **kwargs):
            ref = None
            if (
                self.active
                and self.research_mode.startswith("diag_")
                and self.step in (7, 11, 15, 18)
            ):
                self.shadow = True
                self.shadow_states = {}
                try:
                    ref = self.model_original(*args, **kwargs)[0]
                finally:
                    self.shadow = False
            result = self.outer_native(*args, **kwargs)
            if self.active:
                row = self.rows[-1]
                row["computed_blocks"] = sorted(
                    set(row["computed_blocks"]) | set(row.get("extra_full_blocks", []))
                )
                if self.research_mode == "auto_direction" and row.get(
                    "selection_profiles"
                ):
                    best = max(row["selection_profiles"], key=lambda r: r["score"])
                    self.targets = [best["block"]]
                    row["next_correction_block"] = best["block"]
                if ref is not None:
                    row["same_input_dense_velocity"] = compare(result[0], ref)
                    self.shadow_states = {}
            return result

        self.model.forward = outer

    def begin(self, mode):
        self.research_mode = mode
        self.shadow = False
        named = {
            "old_multi": [7, 15, 23, 31, 39, 47, 55],
            "diag_none": [7, 15, 23, 31, 39, 47, 55],
            "diag_early": [1, 2, 3, 4, 5, 6, 7, 15, 23, 55],
            "old_front": [1, 2, 3, 4, 5, 6],
            "exactprefix6": [1, 2, 3, 4, 5, 6],
        }
        match = re.fullmatch(r"(old|exact|tangent)(\d+)(text)?", mode)
        self.targets = named.get(mode, [int(match[2])] if match else [23])
        if mode == "auto_direction":
            self.targets = [1]
        super().reset(
            "dense" if mode == "dense" else "fixed",
            20,
            correction=False,
            forced=[0, 1, 2, 3, 4, 8, 12, 16, 19],
            target=23,
        )

    def block_forward(self, layer, h, text, temb, rope, kwargs):
        orig, block = self.originals[layer], self.blocks[layer]
        single = layer >= self.dual_count
        if self.shadow:
            out = orig(
                hidden_states=h,
                encoder_hidden_states=text,
                temb=temb,
                image_rotary_emb=rope,
                **kwargs,
            )
            if layer in self.targets:
                self.shadow_states[layer] = out[1][:, self.order].float()
            return out
        if (
            self.active
            and self.research_mode == "auto_direction"
            and self.full
            and 0 < layer < len(self.blocks) - 1
        ):
            # All evidence comes from this scheduled full call and older full anchors.
            # No extra model/profile call is used to choose the next correction site.
            history = list(self.hist.get(layer, []))
            oldtarget = self.target
            self.target = layer
            try:
                out = super().block_forward(layer, h, text, temb, rope, kwargs)
            finally:
                self.target = oldtarget
            if len(history) >= 2:
                a, b = history[-1], history[-2]
                gs = gates(block, temb, single)
                sa = preadd(a["parts"], gs, text.shape[1], single)[0, self.indices]
                sb = preadd(b["parts"], gs, text.shape[1], single)[0, self.indices]
                q = (sa - sb) * (self.sigma - a["sigma"]) / (a["sigma"] - b["sigma"])
                true = preadd(self.hist[layer][-1]["parts"], gs, text.shape[1], single)[
                    0, self.indices
                ]
                y = true - sa
                qc = q - q.mean(0)
                yc = y - y.mean(0)
                rho = (qc * yc).sum() / (qc.norm() * yc.norm()).clamp_min(1e-20)
                score = rho.clamp_min(0).square()
                self.row.setdefault("selection_profiles", []).append(
                    dict(
                        block=layer,
                        score=float(score),
                        centered_cosine=float(rho),
                        error_mse=float(y.square().mean()),
                        source_anchor_steps=[b["step"], a["step"]],
                        calibration_step=self.step,
                    )
                )
            return out
        if (
            not self.active
            or self.research_mode == "dense"
            or layer not in self.targets
        ):
            return super().block_forward(layer, h, text, temb, rope, kwargs)
        oldtarget = self.target
        self.target = layer
        try:
            if self.full:
                return super().block_forward(layer, h, text, temb, rope, kwargs)
            mode = self.research_mode
            if mode.startswith("old") or mode == "auto_direction":
                self.correction = True
                try:
                    return super().block_forward(layer, h, text, temb, rope, kwargs)
                finally:
                    self.correction = False
            base_text, base = super().block_forward(layer, h, text, temb, rope, kwargs)
            if mode == "none":
                return base_text, base
            if mode.startswith("exact"):
                actual = orig(
                    hidden_states=h,
                    encoder_hidden_states=text,
                    temb=temb,
                    image_rotary_emb=rope,
                    **kwargs,
                )
                self.row.setdefault("extra_full_blocks", []).append(layer)
                return (
                    actual[0]
                    if mode.endswith("text") or mode.startswith("exactprefix")
                    else base_text
                ), actual[1]
            if mode.startswith("diag_") and self.step not in (7, 11, 15, 18):
                return base_text, base
            hist = self.hist[layer]
            a, b = hist[-1], hist[-2]
            gs = gates(block, temb, single)
            sa = preadd(a["parts"], gs, text.shape[1], single)[0, self.order]
            sb = preadd(b["parts"], gs, text.shape[1], single)[0, self.order]
            q = (sa - sb) * (self.sigma - a["sigma"]) / (a["sigma"] - b["sigma"])
            _, true = sparse_residual(block, h, text, temb, rope, self.indices, single)
            y = true[0] - sa[:64]
            correction, stats = fit_correction(
                h[0, self.order], a["input"][0], sa, q, y, mode.startswith("tangent")
            )
            candidate = (h[:, self.order].float() + (sa + correction)[None]).to(h.dtype)
            stats.update(
                block=layer,
                profile_before_mse=float(y.square().mean()),
                profile_after_mse=float((y - correction[:64]).square().mean()),
            )
            if mode.startswith("diag_"):
                actual, parts = capture_native(
                    block, orig, h, text, temb, rope, kwargs, single
                )
                true_r = preadd(parts, gs, text.shape[1], single)[0, self.order]
                residual_error = true_r - sa
                approx = base[:, self.order].float()
                actual_h = actual[1][:, self.order].float()
                stats.update(
                    local_raw_ratio=float(
                        (true_r - sa - correction).square().mean()
                        / residual_error.square().mean().clamp_min(1e-20)
                    ),
                    local_ln_ratio=float(
                        (ln(candidate) - ln(actual_h)).square().mean()
                        / (ln(approx) - ln(actual_h)).square().mean().clamp_min(1e-20)
                    ),
                    correction_cast_retention=float(
                        (candidate.float() - approx).square().sum()
                        / correction.square().sum().clamp_min(1e-20)
                    ),
                    tangent_error_fraction=float(
                        tangent(residual_error, approx[0]).square().sum()
                        / residual_error.square().sum().clamp_min(1e-20)
                    ),
                    local_output_mse=float((approx - actual_h).square().mean()),
                )
                shadow = self.shadow_states[layer]
                stats.update(
                    accumulated_hidden_mse=float((approx - shadow).square().mean()),
                    corrected_accumulated_hidden_mse=float(
                        (candidate.float() - shadow).square().mean()
                    ),
                    accumulated_ln_mse=float((ln(approx) - ln(shadow)).square().mean()),
                    corrected_accumulated_ln_mse=float(
                        (ln(candidate) - ln(shadow)).square().mean()
                    ),
                )
                self.row["profiles"].append(stats)
                return base_text, base
            base[:, self.order] = candidate
            self.row["profiles"].append(stats)
            return base_text, base
        finally:
            self.target = oldtarget
