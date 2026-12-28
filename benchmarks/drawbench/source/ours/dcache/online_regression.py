"""Model-independent online regressions with disjoint fitting/validation tokens."""

import torch


def affine_direction(q, y, idx, nonnegative=True):
    qp = q[:, idx]
    mq, mu = qp.mean(1, keepdim=True), y.mean(1, keepdim=True)
    centered = qp - mq
    alpha = (centered * (y - mu)).sum() / (
        1.01 * centered.square().sum().clamp_min(1e-20)
    )
    if nonnegative:
        alpha = alpha.clamp_min(0)
    return mu + alpha * (q - mq), alpha


def ridge_fit(features, targets, strength=0.1):
    """Per-output intercept plus ridge over standardized, low-rank token features."""
    xm, ym = features.mean(0), targets.mean(0)
    scale = (features - xm).square().mean(0).sqrt().clamp_min(1e-6)
    z = (features - xm) / scale
    gram = z.T @ z
    regularizer = strength * len(features) * torch.eye(z.shape[1], device=z.device)
    weight = torch.linalg.solve(gram + regularizer, z.T @ (targets - ym))
    return xm, scale, ym, weight


def ridge_predict(features, fitted):
    xm, scale, ym, weight = fitted
    return ym + ((features - xm) / scale) @ weight


def state_correction(delta, y, idx, projection):
    """Use current input displacement to interpolate observed residual error.

    48/64 profile tokens fit the model; 16/64 choose a gain against mean-only.
    The selected gain is frozen before refitting on all 64 observed tokens.
    The gain is per call/CFG branch, not inferred from dense/future outputs.
    """
    assert delta.shape[0] == y.shape[0] == 1 and len(idx) == 64
    with torch.autocast(device_type=delta.device.type, enabled=False):
        features = delta[0].float() @ projection.float()
        sampled, target = features[idx], y[0].float()
        train = torch.arange(64, device=idx.device) % 4 != 3
        valid = ~train
        fitted = ridge_fit(sampled[train], target[train])
        candidate = ridge_predict(sampled[valid], fitted)
        mean = target[train].mean(0, keepdim=True)
        gains = torch.tensor([0.0, 0.25, 0.5, 1.0], device=delta.device)
        predictions = mean + gains[:, None, None] * (candidate - mean)
        losses = (predictions - target[valid]).square().mean((1, 2))
        best = losses.argmin()
        # A 2% validation margin limits accidental acceptance on 16 tokens.
        gain = gains[best] if bool(losses[best] < 0.98 * losses[0]) else gains[0]
        all_fitted = ridge_fit(sampled, target)
        predicted = ridge_predict(features, all_fitted)
        mu = target.mean(0, keepdim=True)
        correction = mu + gain * (predicted - mu)
        stats = {
            "state_gain": float(gain),
            "validation_mean_mse": float(losses[0]),
            "validation_candidate_mse": float(losses[-1]),
            "validation_selected_mse": float(losses[best]),
            "train_tokens": 48,
            "validation_tokens": 16,
            "feature_rank": projection.shape[1],
        }
        return correction[None], stats


def residual_state_correction(delta, q, y, projection):
    """H3: retain nonnegative historical fit; predict only its remaining error.

    Train both components on 48 profile tokens, select nonnegative state gain on
    the other 16, then refit on all 64. Dense/future trajectories are not used.
    q is ordered with the 64 measured tokens first, as in H3's existing fitter.
    """
    with torch.autocast(device_type=delta.device.type, enabled=False):
        features = delta[0].float() @ projection.float()
        idx = torch.arange(64, device=delta.device)
        train = idx[idx % 4 != 3]
        valid = idx[idx % 4 == 3]
        base_train, _ = affine_direction(q[None], y[None, train], train, True)
        remaining_train = y[train] - base_train[0, train]
        fitted = ridge_fit(features[train], remaining_train)
        extra_valid = ridge_predict(features[valid], fitted)
        error_valid = y[valid] - base_train[0, valid]
        gains = torch.tensor([0.0, 0.25, 0.5, 1.0], device=delta.device)
        losses = (
            (error_valid[None] - gains[:, None, None] * extra_valid[None])
            .square()
            .mean((1, 2))
        )
        best = losses.argmin()
        gain = gains[best] if bool(losses[best] < 0.98 * losses[0]) else gains[0]
        base, alpha = affine_direction(q[None], y[None], idx, True)
        full_fit = ridge_fit(features[idx], y - base[0, idx])
        extra = ridge_predict(features, full_fit)
        correction = base[0] + gain * extra
        return (
            correction,
            alpha,
            {
                "state_gain": float(gain),
                "validation_base_mse": float(losses[0]),
                "validation_selected_mse": float(
                    losses[best] if gain > 0 else losses[0]
                ),
                "train_tokens": 48,
                "validation_tokens": 16,
                "feature_rank": projection.shape[1],
            },
        )


def channel_direction_correction(q, y, forced_gain=None):
    """Nonnegative diagonal reshaping, shrunk to the original scalar direction."""

    def fit(indices):
        qp, yp = q[indices], y[indices]
        mq, mu = qp.mean(0), yp.mean(0)
        Q, Y = qp - mq, yp - mu
        alpha = ((Q * Y).sum() / (1.01 * Q.square().sum().clamp_min(1e-20))).clamp_min(
            0
        )
        var = Q.square().sum(0)
        per_channel = ((Q * Y).sum(0) + 4 * var * alpha) / (5 * var).clamp_min(1e-20)
        per_channel = torch.minimum(per_channel.clamp_min(0), 4 * alpha)
        return mq, mu, alpha, per_channel

    idx = torch.arange(64, device=q.device)
    train = idx[idx % 4 != 3]
    valid = idx[idx % 4 == 3]
    mq, mu, alpha, channel = fit(train)
    base = mu + alpha * (q[valid] - mq)
    candidate = mu + channel * (q[valid] - mq)
    gains = torch.tensor([0.0, 0.25, 0.5, 1.0], device=q.device)
    losses = (
        (base[None] + gains[:, None, None] * (candidate - base)[None] - y[valid])
        .square()
        .mean((1, 2))
    )
    best = losses.argmin()
    gain = gains[best] if bool(losses[best] < 0.98 * losses[0]) else gains[0]
    if forced_gain is not None:
        assert 0 <= forced_gain <= 1
        gain = torch.tensor(float(forced_gain), device=q.device)
    mq, mu, alpha, channel = fit(idx)
    coefficient = (1 - gain) * alpha + gain * channel
    correction = mu + coefficient * (q - mq)
    return (
        correction,
        alpha,
        {
            "channel_gain": float(gain),
            "coefficient_min": float(coefficient.min()),
            "coefficient_max": float(coefficient.max()),
            "validation_base_mse": float(losses[0]),
            "validation_losses": losses.tolist(),
            "forced_gain": forced_gain,
            "validation_selected_mse": float(losses[(gains - gain).abs().argmin()]),
            "train_tokens": 48,
            "validation_tokens": 16,
            "shrinkage": 4.0,
            "coefficient_cap_ratio": 4.0,
        },
    )


def spatial_basis(coords):
    """Five bounded polynomial coordinates, shared over video time slices."""
    xy = coords[:, 1:3].float()
    lo, hi = xy.min(0).values, xy.max(0).values
    xy = 2 * (xy - lo) / (hi - lo).clamp_min(1e-6) - 1
    x, y = xy.unbind(1)
    return torch.stack([x, y, x * x, y * y, x * y], 1)


def spatial_residual_correction(base, target, features, gain=0.25):
    """Use the existing 64 current profiles to fit only spatial residual bias."""
    with torch.autocast(device_type=base.device.type, enabled=False):
        remainder = target.float() - base[: len(target)].float()
        fitted = ridge_fit(features[: len(target)].float(), remainder, strength=0.1)
        extra = ridge_predict(features.float(), fitted)
        correction = base.float() + gain * extra
        return correction, dict(
            spatial_gain=gain,
            spatial_features=features.shape[1],
            spatial_extra_rms=float((gain * extra).square().mean().sqrt()),
        )


def bounded_state_features(h, anchor_h, sa, q):
    """Six current covariates: log magnitudes and normalized alignments."""
    h = h.float()
    delta = h - anchor_h.float()
    sa = sa.float()
    q = q.float()

    def rms(v):
        return v.square().mean(1).sqrt().clamp_min(1e-8)

    def cosine(a, b):
        return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)

    return torch.stack(
        [
            rms(h).log(),
            rms(delta).log(),
            rms(sa).log(),
            rms(q).log(),
            cosine(h, delta),
            cosine(delta, sa),
        ],
        1,
    )


def bounded_state_residual_correction(base, target, features, gain=0.25):
    with torch.autocast(device_type=base.device.type, enabled=False):
        fit = ridge_fit(
            features[: len(target)].float(),
            target.float() - base[: len(target)].float(),
            strength=0.1,
        )
        mean, scale, intercept, weight = fit
        z = (features.float() - mean) / scale
        extra = intercept + z.clamp(-3, 3) @ weight
        return base.float() + gain * extra, dict(
            bounded_state_gain=gain,
            bounded_state_fraction_clipped=float((z.abs() > 3).any(1).float().mean()),
            bounded_state_max_standardized_feature=float(z.abs().max()),
            bounded_state_extra_rms=float((gain * extra).square().mean().sqrt()),
        )
