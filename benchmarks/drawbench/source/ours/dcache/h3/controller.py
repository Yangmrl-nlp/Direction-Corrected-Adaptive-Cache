"""H3 cache controller, migrated without changing tensor arithmetic.

See README for causal anchors, gate reuse, profile calibration and feedback.
Historical diagnostic variants are kept for reproducing earlier ablations.
"""

import functools
import inspect
import time
import torch
from .profile import sparse_parts
from .structure_probe import capture_structure
from ..scheduler import RiskScheduler, sample_input, progress_increment
from ..front_observer import FrontObserver
from ..online_regression import (
    residual_state_correction,
    channel_direction_correction,
    spatial_basis,
    spatial_residual_correction,
    bounded_state_features,
    bounded_state_residual_correction,
)

PROBE_STEPS = {2, 5, 9, 14, 17}
PROBE_LAYERS = {0, 10, 20, 30, 40, 49}


def score(pred, true):
    a = pred.float().flatten()
    b = true.float().flatten()
    e = a - b
    return dict(
        mse=e.square().mean(),
        relative_l2=e.norm() / b.norm().clamp_min(1e-20),
        cosine=a @ b / (a.norm() * b.norm()).clamp_min(1e-20),
    )


def temporal(q, y, n):
    mq = q[:n].mean(0)
    mu = y.mean(0)
    cq = q[:n] - mq
    alpha = (
        (cq * (y - mu)).sum() / (1.01 * cq.square().sum().clamp_min(1e-20))
    ).clamp_min(0)
    return (mu + alpha * (q - mq), alpha)


class Control:
    def __init__(self, pipe, cache_device="cuda:1"):
        self.m = getattr(pipe, "transformer_ref", getattr(pipe, "transformer", None))
        if self.m is None:
            raise AttributeError("Pipeline has neither transformer_ref nor transformer")
        self.original = self.m.forward
        self.mode = "off"
        self.cache_device = cache_device
        for layer, block in enumerate(self.m.transformer_blocks):
            orig = block.forward

            def wrapped(
                h,
                temb,
                idx,
                rope,
                *args,
                _layer=layer,
                _block=block,
                _orig=orig,
                **kwargs,
            ):
                if (
                    self.mode != "off"
                    and _layer == 0
                    and self.front_observer is not None
                ):
                    parts = {}

                    def save(name):
                        def capture(module, inputs, value):
                            parts[name] = (
                                value if name == "g" else value[:, self.profile]
                            )

                        return capture

                    handles = [
                        module.register_forward_hook(save(name))
                        for name, module in [
                            ("A", _block.attn),
                            ("M", _block.ff),
                            ("g", _block.adaln_proj),
                        ]
                    ]
                    try:
                        out = _orig(h, temb, idx, rope, *args, **kwargs)
                    finally:
                        for handle in handles:
                            handle.remove()
                    ii = idx[self.profile]
                    signal = self.front_observer.observe(
                        self.i,
                        self.full,
                        parts["A"],
                        parts["M"],
                        parts["g"][2].index_select(0, ii),
                        parts["g"][5].index_select(0, ii),
                        out[:, self.profile],
                        influence=max(0.0, 1.0 - self.t)
                        if self.front_clean_weight
                        else 1.0,
                    )
                    self.row["front_signal"] = signal
                    if signal["fired"]:
                        self.full = True
                        self.selected = set(self.band)
                        self.row.update(
                            full=True,
                            cached_blocks=[],
                            computed_blocks=list(range(len(self.m.transformer_blocks))),
                            step_trigger=dict(
                                kind="current_front_innovation", **signal
                            ),
                        )
                    return out
                if self.mode == "off" or _layer not in self.band:
                    return _orig(h, temb, idx, rope, *args, **kwargs)
                layer_full = self.full or (
                    (self.adaptive or self.risk_scheduler is not None)
                    and _layer in self.selected
                )
                if layer_full:
                    parts = {}
                    handles = []
                    capture_parts = self.use_parts or (_layer == 20 and self.use_preadd)
                    if capture_parts:

                        def hook(name):
                            def capture(module, args, value):
                                parts[name] = value

                            return capture

                        handles = [
                            module.register_forward_hook(hook(name))
                            for name, module in [
                                ("A", _block.attn),
                                ("M", _block.ff),
                                ("g", _block.adaln_proj),
                            ]
                        ]
                    try:
                        out = _orig(h, temb, idx, rope, *args, **kwargs)
                    finally:
                        for handle in handles:
                            handle.remove()
                    if self.diagnostics and self.i == 2 and (_layer in PROBE_LAYERS):
                        sel = self.order[self.evalpos]
                        probe, _ = sparse_parts(_block, h, temb, idx, rope, sel)
                        self.diag.append(
                            dict(
                                step=self.i,
                                block=_layer,
                                probe_tokens=len(sel),
                                sparse_vs_native_output=score(probe, out[:, sel]),
                            )
                        )
                    if self.risk_scheduler is not None:
                        error = None
                        if self.hist[_layer]:
                            old = self.hist[_layer][-1]
                            sel = self.profile
                            ii = idx[sel]
                            oa = old["A"][:, self.profile_cache].to(h.device)
                            om = old["M"][:, self.profile_cache].to(h.device)
                            ga_obs = parts["g"][2].index_select(0, ii)
                            gm_obs = parts["g"][5].index_select(0, ii)
                            predicted = (h[:, sel] + ga_obs * oa) + gm_obs * om
                            error = float(
                                (out[:, sel].float() - predicted.float())
                                .square()
                                .mean()
                                .sqrt()
                                / out[:, sel]
                                .float()
                                .square()
                                .mean()
                                .sqrt()
                                .clamp_min(1e-8)
                            )
                        self.risk_scheduler.observe(
                            _layer,
                            error,
                            refresh_anchor=not self.coherent_anchors or self.full,
                        )
                        self.row["scheduler_observations"].append(
                            dict(
                                block=_layer,
                                relative_error=error,
                                anchor_refreshed=not self.coherent_anchors or self.full,
                            )
                        )
                        if self.coherent_anchors and not self.full:
                            return out
                    ent = dict(step=self.i, t=self.t)
                    if self.adaptive:
                        sel = self.profile
                        if self.hist[_layer]:
                            old = self.hist[_layer][-1]
                            oldr = old["r"][:, self.profile_cache].to(h.device)
                            pred = (h[:, sel].float() + oldr).to(h.dtype)
                            rms = (
                                out[:, sel].float() - pred.float()
                            ).square().mean().sqrt() / out[
                                :, sel
                            ].float().square().mean().sqrt().clamp_min(1e-08)
                            dt = max(abs(self.t - old["t"]), 1e-08)
                            self.rates[_layer] = rms / dt
                            self.row["observed_reuse_error"].append(
                                dict(
                                    block=_layer,
                                    previous_full=old["step"],
                                    relative_rms=rms.detach(),
                                    interval=dt,
                                )
                            )
                        self.last_full[_layer] = self.i
                        self.last_t[_layer] = self.t
                    if self.mode == "gate_guarded":
                        mix = torch.tensor(0.0, device=h.device)
                        if self.hist[_layer]:
                            old = self.hist[_layer][-1]
                            sel = self.profile
                            ii = idx[sel]
                            oa = old["A"][:, self.profile_cache].to(h.device)
                            om = old["M"][:, self.profile_cache].to(h.device)
                            og = old["ga"].to(h.device).index_select(0, ii)
                            ogm = old["gm"].to(h.device).index_select(0, ii)
                            cg = parts["g"][2].index_select(0, ii)
                            cgm = parts["g"][5].index_select(0, ii)
                            keep = h[:, sel] + og * oa + ogm * om
                            fresh = h[:, sel] + cg * oa + cgm * om
                            delta = fresh.float() - keep.float()
                            err = out[:, sel].float() - keep.float()
                            mix = (
                                (delta * err).sum()
                                / delta.square().sum().clamp_min(1e-20)
                            ).clamp(0, 1)
                            self.row["gate_fits"].append(
                                dict(
                                    block=_layer,
                                    old_anchor=old["step"],
                                    new_anchor=self.i,
                                    n=len(sel),
                                    mix=mix.detach(),
                                )
                            )
                        ent["mix"] = mix.to(self.cache_device)
                    if self.use_parts:
                        ent.update(
                            A=parts["A"].to(self.cache_device),
                            M=parts["M"].to(self.cache_device),
                            ga=parts["g"][2].to(self.cache_device),
                            gm=parts["g"][5].to(self.cache_device),
                        )
                    else:
                        ent["r"] = (out.float() - h.float()).to(self.cache_device)
                        if capture_parts:
                            ga = parts["g"][2].index_select(0, idx)
                            gm = parts["g"][5].index_select(0, idx)
                            ent["s"] = (
                                ga.float() * parts["A"].float()
                                + gm.float() * parts["M"].float()
                            ).to(self.cache_device)
                    if _layer == 20 and (
                        self.mode == "gate_preadd_state"
                        or self.bounded_state_correction
                    ):
                        ent["input"] = h[:, self.order].to(self.cache_device)
                    if _layer == 20 and self.structure_probe:
                        ent["structure_input"] = h[:, self.structure_tokens].to(
                            self.cache_device
                        )
                    self.hist[_layer].append(ent)
                    self.hist[_layer] = (
                        self.hist[_layer][-2:]
                        if _layer == 20 and self.use_preadd
                        else self.hist[_layer][-1:]
                    )
                    return out
                a = self.hist[_layer][-1]
                assert a["step"] < self.i
                extra = {}
                if self.use_parts:
                    aa = a["A"].to(h.device)
                    am = a["M"].to(h.device)
                    if self.mode in ["parts_hold", "split5", "split10"]:
                        ga = a["ga"].to(h.device)
                        gm = a["gm"].to(h.device)
                    else:
                        g = _block.adaln_proj(temb)
                        ga = g[2]
                        gm = g[5]
                        if self.mode == "gate_guarded":
                            mix = a["mix"].to(h.device)
                            og = a["ga"].to(h.device)
                            omg = a["gm"].to(h.device)
                            ga = (og.float() + mix * (ga.float() - og.float())).to(
                                h.dtype
                            )
                            gm = (omg.float() + mix * (gm.float() - omg.float())).to(
                                h.dtype
                            )
                    ga = ga.index_select(0, idx)
                    gm = gm.index_select(0, idx)
                    out = h + ga * aa
                    out = out + gm * am
                else:
                    out = (h.float() + a["r"].to(h.device)).to(h.dtype)
                if _layer in self.split_layers:
                    _, parts = sparse_parts(_block, h, temb, idx, rope, self.profile)
                    ua = ga * aa
                    um = gm * am
                    du = (
                        parts["A"].to(h.dtype).float() - ua[:, self.profile].float()
                    ).mean(1, keepdim=True)
                    dm = (
                        parts["M"].to(h.dtype).float() - um[:, self.profile].float()
                    ).mean(1, keepdim=True)
                    uv = (ua[:, self.video].float() + du).to(h.dtype)
                    mv = (um[:, self.video].float() + dm).to(h.dtype)
                    out[:, self.video] = h[:, self.video] + uv + mv
                    self.row["profiles"].append(
                        dict(
                            block=_layer,
                            n=len(self.profile),
                            anchors=[a["step"]],
                            correction_u_rms=du.square().mean().sqrt(),
                            correction_m_rms=dm.square().mean().sqrt(),
                        )
                    )
                if _layer == 20 and self.use_preadd:
                    b = self.hist[_layer][-2]
                    assert b["step"] < a["step"]
                    profile, parts = sparse_parts(
                        _block, h, temb, idx, rope, self.profile
                    )
                    order = self.order
                    n = len(self.profile)
                    ratio = (self.t - a["t"]) / (a["t"] - b["t"])
                    if self.use_parts:
                        sa = (ga.float() * aa.float() + gm.float() * am.float())[
                            0, order
                        ]
                        ba = b["A"].to(h.device)
                        bm = b["M"].to(h.device)
                        sb = (ga.float() * ba.float() + gm.float() * bm.float())[
                            0, order
                        ]
                        del ba, bm
                    else:
                        sa = a["s"][:, self.order_cache].to(h.device)[0]
                        sb = b["s"][:, self.order_cache].to(h.device)[0]
                    q = (sa - sb) * ratio
                    y = (parts["A"] + parts["M"])[0] - sa[:n]
                    raw_cosine = (q[:n] * y).sum() / (
                        q[:n].norm() * y.norm()
                    ).clamp_min(1e-20)
                    centered_q = q[:n] - q[:n].mean(0)
                    centered_y = y - y.mean(0)
                    raw_alpha = (centered_q * centered_y).sum() / (
                        1.01 * centered_q.square().sum().clamp_min(1e-20)
                    )
                    direction_cosine = (centered_q * centered_y).sum() / (
                        centered_q.norm() * centered_y.norm()
                    ).clamp_min(1e-20)
                    fit_info = {}
                    if self.mode == "gate_preadd_mean":
                        correction = y.mean(0).expand_as(q)
                        alpha = None
                    elif self.mode in (
                        "gate_preadd_channel",
                        "gate_preadd_channel_probe",
                    ):
                        correction, alpha, fit_info = channel_direction_correction(
                            q,
                            y,
                            forced_gain=1.0
                            if self.mode == "gate_preadd_channel_probe"
                            else None,
                        )
                    elif self.mode == "gate_preadd_state":
                        if self.state_projection is None:
                            generator = torch.Generator().manual_seed(42)
                            self.state_projection = (
                                torch.randint(
                                    0, 2, (h.shape[-1], 8), generator=generator
                                ).float()
                                * 2
                                - 1
                            ).to(h.device) / h.shape[-1] ** 0.5
                        delta = h[:, order].float() - a["input"].to(h.device).float()
                        correction, alpha, fit_info = residual_state_correction(
                            delta, q, y, self.state_projection
                        )
                    else:
                        correction, alpha = temporal(q, y, n)
                    if self.bounded_state_correction:
                        state_x = bounded_state_features(
                            h[0, order], a["input"].to(h.device)[0], sa, q
                        )
                        correction, state_info = bounded_state_residual_correction(
                            correction, y, state_x
                        )
                        fit_info.update(state_info)
                    if self.spatial_correction:
                        correction, spatial_info = spatial_residual_correction(
                            correction, y, self.spatial_features
                        )
                        fit_info.update(spatial_info)
                    before = (
                        out[:, order[self.evalpos]].clone()
                        if self.diagnostics and self.i in PROBE_STEPS
                        else None
                    )
                    candidate = (h[:, order].float() + (sa + correction)[None]).to(
                        h.dtype
                    )
                    beta = None
                    if self.mode in ["safe_old", "adaptive_fix", "gate_preadd_safe"]:
                        origin = out[:, order]
                        delta = candidate.float() - origin.float()
                        dp = delta[:, :n]
                        err = profile.float() - origin[:, :n].float()
                        beta = (
                            (dp * err).sum() / dp.square().sum().clamp_min(1e-20)
                        ).clamp(0, 1)
                        out[:, order] = (origin.float() + beta * delta).to(h.dtype)
                    else:
                        out[:, order] = candidate
                    self.row["profiles"].append(
                        dict(
                            block=20,
                            n=n,
                            alpha=alpha.detach() if alpha is not None else None,
                            raw_alpha=raw_alpha.detach(),
                            profile_raw_direction_cosine=raw_cosine.detach(),
                            profile_centered_direction_cosine=direction_cosine.detach(),
                            beta=beta.detach() if beta is not None else None,
                            anchors=[b["step"], a["step"]],
                            ratio=ratio,
                            **fit_info,
                        )
                    )
                    if self.structure_probe:
                        capture_structure(
                            self,
                            _block,
                            _orig,
                            h,
                            temb,
                            idx,
                            rope,
                            sa,
                            q,
                            correction,
                            y,
                            a,
                            args,
                            kwargs,
                        )
                    if self.observe_defect:
                        residual_rms = (
                            (profile.float() - out[:, self.profile].float())
                            .square()
                            .mean()
                            .sqrt()
                        )
                        output_rms = (
                            profile.float().square().mean().sqrt().clamp_min(1e-08)
                        )
                        relative = float(residual_rms / output_rms)
                        if self.defect_ref is None:
                            self.defect_ref = relative
                        self.last_defect = dict(
                            step=self.i,
                            relative_rms=relative,
                            absolute_rms=float(residual_rms),
                            output_rms=float(output_rms),
                            initial_defect=self.defect_ref,
                        )
                        self.row["profile_defect"] = self.last_defect.copy()
                    if before is not None:
                        extra = dict(
                            before=before,
                            q=q[self.evalpos],
                            sa=sa[self.evalpos],
                            correction=correction[self.evalpos],
                        )
                if (
                    self.diagnostics
                    and self.i in PROBE_STEPS
                    and (_layer in PROBE_LAYERS)
                ):
                    sel = self.order[self.evalpos]
                    if self.native_probe and _layer == 20:
                        pp = {}

                        def hk(name):
                            def save(module, args, value):
                                pp[name] = value[:, sel] if name != "g" else value

                            return save

                        handles = [
                            module.register_forward_hook(hk(name))
                            for name, module in [
                                ("A", _block.attn),
                                ("M", _block.ff),
                                ("g", _block.adaln_proj),
                            ]
                        ]
                        try:
                            truth = _orig(h, temb, idx, rope, *args, **kwargs)[:, sel]
                        finally:
                            for handle in handles:
                                handle.remove()
                        true_parts = dict(
                            A=pp["g"][2].index_select(0, idx[sel]).float()
                            * pp["A"].float(),
                            M=pp["g"][5].index_select(0, idx[sel]).float()
                            * pp["M"].float(),
                        )
                    else:
                        truth, true_parts = sparse_parts(
                            _block, h, temb, idx, rope, sel
                        )
                    true_r = truth.float() - h[:, sel].float()
                    pred_r = out[:, sel].float() - h[:, sel].float()
                    d = dict(
                        step=self.i,
                        block=_layer,
                        anchor=a["step"],
                        age=self.i - a["step"],
                        probe_tokens=len(sel),
                        residual=score(pred_r, true_r),
                        output=score(out[:, sel], truth),
                    )
                    if self.use_parts:
                        oldga = a["ga"].to(h.device).index_select(0, idx)
                        oldgm = a["gm"].to(h.device).index_select(0, idx)
                        held = h + oldga * aa + oldgm * am
                        d["same_input_old_gate_residual"] = score(
                            held[:, sel].float() - h[:, sel].float(), true_r
                        )
                    if extra:
                        ts = (true_parts["A"] + true_parts["M"])[0]
                        target = ts - extra["sa"]
                        q = extra["q"]
                        corr = extra["correction"]
                        n = len(self.profile)
                        d["preadd_before_output"] = score(extra["before"], truth)
                        d["preadd_after_output"] = score(out[:, sel], truth)
                        d["profile_fit"] = score(corr[:n], target[:n])
                        d["heldout_fit"] = score(corr[n:], target[n:])
                        d["heldout_zero"] = score(
                            torch.zeros_like(target[n:]), target[n:]
                        )
                        mq = q.mean(0)
                        mu = target.mean(0)
                        cq = q - mq
                        al = (
                            (cq * (target - mu)).sum()
                            / (1.01 * cq.square().sum().clamp_min(1e-20))
                        ).clamp_min(0)
                        d["oracle_affine"] = score(mu + al * cq, target)
                        d["oracle_alpha"] = al
                        d["mean_only"] = score(
                            target[:n].mean(0).expand_as(target), target
                        )
                    self.diag.append(d)
                return out

            block.forward = wrapped

        @functools.wraps(self.original)
        def forward(*args, **kwargs):
            if self.mode == "off":
                return self.original(*args, **kwargs)
            kw = inspect.signature(self.original).bind(*args, **kwargs).arguments
            self.t = float(kw["timestep"][0])
            self.full = self.mode == "dense" or self.i in self.full_set
            trigger = None
            if (
                self.feedback
                and (not self.full)
                and (self.extra_full > 0)
                and (self.i >= 8)
            ):
                assert (
                    self.last_defect is not None
                    and self.last_defect["step"] == self.i - 1
                )
                value = self.last_defect["relative_rms"] / max(self.defect_ref, 1e-08)
                fired = value >= self.feedback_threshold or self.i >= 14
                trigger = dict(
                    kind="previous_profile_defect",
                    previous_step=self.i - 1,
                    relative_rms=self.last_defect["relative_rms"],
                    initial_defect=self.defect_ref,
                    ratio=value,
                    threshold=self.feedback_threshold,
                    forced_deadline=self.i >= 14,
                    fired=fired,
                )
                if fired:
                    self.full = True
                    self.extra_full -= 1
            if self.adaptive_steps:
                sample = kw["hidden_states"][:, ::29].float()
                if not self.full and self.extra_full > 0 and (self.i >= 8):
                    a, b = (self.input_anchors[-1], self.input_anchors[-2])
                    rho = float(
                        (sample - a).square().mean().sqrt()
                        / (a - b).square().mean().sqrt().clamp_min(1e-08)
                    )
                    fired = rho >= self.rho_threshold or self.i >= 14
                    trigger = dict(
                        rho=rho,
                        threshold=self.rho_threshold,
                        forced_deadline=self.i >= 14,
                        fired=fired,
                    )
                    if fired:
                        self.full = True
                        self.extra_full -= 1
                if self.full:
                    self.input_anchors = (
                        self.input_anchors + [sample.detach().clone()]
                    )[-2:]
            if self.video is None and self.band:
                self.video = kw["video_indices"]
                tt = kw["position_ids"][self.video, 0]
                times = torch.unique(tt, sorted=True)
                pool = self.video[~torch.isin(tt, times[3::4])]
                generator = torch.Generator(device="cuda").manual_seed(42)
                pool = pool[
                    torch.randperm(len(pool), generator=generator, device="cuda")
                ]
                self.profile = pool[:64]
                self.order = torch.cat(
                    [self.profile, self.video[~torch.isin(self.video, self.profile)]]
                )
                self.order_cache = self.order.to(self.cache_device)
                self.profile_cache = self.profile.to(self.cache_device)
                self.evalpos = torch.cat(
                    [
                        torch.arange(64, device="cuda"),
                        64
                        + torch.randperm(
                            len(self.order) - 64, generator=generator, device="cuda"
                        )[:512],
                    ]
                )
                if self.spatial_correction:
                    self.spatial_features = spatial_basis(
                        kw["position_ids"][self.order]
                    )
                if self.structure_probe:
                    generator2 = torch.Generator(device="cuda").manual_seed(991711)
                    seen = self.video[
                        ~torch.isin(tt, times[3::4])
                        & ~torch.isin(self.video, self.profile)
                    ]
                    unseen = self.video[torch.isin(tt, times[3::4])]
                    seen = seen[
                        torch.randperm(len(seen), generator=generator2, device="cuda")[
                            :512
                        ]
                    ]
                    unseen = unseen[
                        torch.randperm(
                            len(unseen), generator=generator2, device="cuda"
                        )[:512]
                    ]
                    self.structure_tokens = torch.cat([self.profile, seen, unseen])
                    self.structure_split = torch.cat(
                        [
                            torch.zeros(64),
                            torch.ones(len(seen)),
                            torch.full((len(unseen),), 2),
                        ]
                    ).long()
                    self.structure_coords = kw["position_ids"][
                        self.structure_tokens
                    ].float()
                    reverse = torch.empty(
                        len(kw["position_ids"]), device="cuda", dtype=torch.long
                    )
                    reverse[self.order] = torch.arange(len(self.order), device="cuda")
                    self.structure_order_pos = reverse[self.structure_tokens]

            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            start = time.perf_counter()
            if self.i == 0:
                self.first = start
            decision = None
            if self.risk_scheduler is not None:
                sample = sample_input(kw["hidden_states"])
                motion = progress_increment(sample, self.scheduler_input, 19)
                self.scheduler_input = sample.detach().clone()
                decision = self.risk_scheduler.decide(self.i, motion)
                self.full = decision["full"]
                trigger = decision
            self.selected = set(self.band) if self.full else set()
            if decision is not None:
                self.selected = set(decision["computed_blocks"]) & self.band
            if self.adaptive and (not self.full):
                risk = torch.stack(
                    [
                        self.rates[layer]
                        * abs(self.t - self.last_t[layer])
                        * (1 + (self.i - self.last_full[layer]) / 4) ** 2
                        for layer in range(50)
                    ]
                )
                risk[0] = float("inf")
                risk[49] = float("inf")
                self.selected = set(torch.topk(risk, self.quota).indices.tolist())
            cached = [] if self.full else sorted(self.band - self.selected)
            self.row = dict(
                scheduler_observations=[],
                step=self.i,
                t=self.t,
                full=self.full,
                cached_blocks=cached,
                computed_blocks=[layer for layer in range(50) if layer not in cached],
                profiles=[],
                gate_fits=[],
                observed_reuse_error=[],
                step_trigger=trigger,
            )
            y = self.original(*args, **kwargs)
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            end = time.perf_counter()
            self.last = end
            self.row["seconds"] = end - start
            self.traces.append(
                dict(
                    step=self.i,
                    x=kw["hidden_states"][:, ::29].detach().cpu(),
                    v=y[0][:, ::29].detach().cpu(),
                    xa=kw["audio_hidden_states"][:, ::7].detach().cpu(),
                    va=y[1][:, ::7].detach().cpu(),
                )
            )
            self.rows.append(self.row)
            print(
                "STEP",
                self.case,
                self.mode,
                self.i,
                "full",
                self.full,
                "seconds",
                round(end - start, 4),
                flush=True,
            )
            self.i += 1
            return y

        self.m.forward = forward

    def begin(self, mode, case, config):
        mode = config.get("variant", mode)
        self.native_probe = config.get("native_probe", False)
        self.structure_probe = config.get("structure_probe", False)
        self.spatial_correction = config.get("spatial_correction", False)
        self.bounded_state_correction = config.get("bounded_state_correction", False)
        self.structure_output = config.get("structure_output")
        self.feedback = config.get("feedback", False)
        self.front_observer = (
            FrontObserver(config.get("front_threshold"))
            if config.get("front_observe")
            else None
        )
        self.front_clean_weight = config.get("front_clean_weight", False)
        self.observe_defect = config.get("observe_defect", False) or self.feedback
        self.feedback_threshold = config.get("feedback_threshold", 2.0)
        self.defect_ref = None
        self.last_defect = None
        self.adaptive_steps = config.get("adaptive_steps", False)
        self.input_anchors = []
        self.extra_full = 1
        self.rho_threshold = config.get("rho_threshold", 10.0)
        self.adaptive = mode in ["adaptive_raw", "adaptive_fix"]
        self.quota = config.get("quota", 16)
        self.rates = [torch.tensor(1e-08, device="cuda") for _ in range(50)]
        self.last_full = [-1] * 50
        self.last_t = [0.0] * 50
        self.risk_scheduler = (
            RiskScheduler(
                len(self.m.transformer_blocks),
                19,
                config["risk_scheduler"]["threshold"],
                global_quantile=config["risk_scheduler"].get("global_quantile", 0.5),
            )
            if config.get("risk_scheduler")
            else None
        )
        self.scheduler_input = None
        self.coherent_anchors = config.get("risk_scheduler", {}).get(
            "coherent_anchors", False
        )
        self.mode = mode
        self.case = case
        self.band = (
            set(range(config["band"][0], config["band"][1] + 1))
            if config["band"]
            else set()
        )
        self.diagnostics = config.get("diagnostics", False)
        self.split_layers = (
            {20}
            if mode == "gate_split20"
            else set(range(9, 50, 10))
            if mode == "split5"
            else set(range(4, 50, 5))
            if mode == "split10"
            else set()
        )
        self.use_parts = mode in [
            "parts_hold",
            "gate",
            "gate_split20",
            "gate_preadd",
            "gate_preadd_safe",
            "gate_preadd_mean",
            "gate_preadd_state",
            "gate_preadd_channel",
            "gate_preadd_channel_probe",
            "split5",
            "split10",
            "gate_guarded",
        ]
        self.use_preadd = mode in [
            "old_diag",
            "old",
            "gate_preadd",
            "gate_preadd_safe",
            "gate_preadd_mean",
            "gate_preadd_state",
            "gate_preadd_channel",
            "gate_preadd_channel_probe",
            "safe_old",
            "adaptive_fix",
        ]
        self.full_set = set(range(19)) if mode == "dense" else set(config["full"])
        self.i = 0
        self.hist = {i: [] for i in self.band}
        self.state_projection = None
        self.video = None
        self.rows = []
        self.traces = []
        self.diag = []

    def finish(self):
        self.mode = "off"

        def cv(x):
            if isinstance(x, torch.Tensor):
                return float(x)
            if isinstance(x, dict):
                return {k: cv(v) for k, v in x.items()}
            if isinstance(x, list):
                return [cv(v) for v in x]
            return x

        self.rows = cv(self.rows)
        self.diag = cv(self.diag)
        self.hist = {}
        self.video = None
