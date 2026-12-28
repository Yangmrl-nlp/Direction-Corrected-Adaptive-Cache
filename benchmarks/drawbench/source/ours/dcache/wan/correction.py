"""Small online regressions; fit tokens and validation tokens remain disjoint."""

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
