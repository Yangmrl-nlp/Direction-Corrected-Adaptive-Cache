"""Fit actual stale-cache error on all rows; prepare the next replay cache."""

import torch


def prepare_cache(old, current, strength=0.75, return_fit=False, ridge=0.3):
    """Modify current cache only; neither old cache nor the real block output."""
    assert 0 < ridge <= 10
    assert old.shape == current.shape and old.dtype == current.dtype
    assert (
        old.device == current.device and old.is_contiguous() and current.is_contiguous()
    )
    assert old.data_ptr() != current.data_ptr(), (
        "Old and freshly captured caches must be separate"
    )
    if current.device.type == "cpu":
        return _prepare_cpu(old, current, strength, return_fit, ridge)
    from .affine_triton import prepare_cuda

    return prepare_cuda(old, current, strength, return_fit, ridge)


def _prepare_cpu(old, current, strength, return_fit, ridge=0.3):
    """CPU reference for calibration and cache ownership tests."""
    channels = current.shape[-1]
    x = old.reshape(-1, channels).float()
    y = current.reshape(-1, channels).float()
    error = y - x
    mx, me = x.mean(0), error.mean(0)
    xc, ec = x - mx, error - me
    variance = xc.square().mean(0)
    covariance = (xc * ec).mean(0)
    beta = covariance / (variance + ridge * variance.mean().clamp_min(1e-12))
    bias = me - beta * mx
    moments = torch.stack((variance, covariance, mx, me))
    params = torch.stack((beta, bias))
    current.copy_(
        (y + strength * (beta * y + bias)).reshape_as(current).to(current.dtype)
    )
    meta = dict(rows=x.shape[0], full_rows=x.shape[0], workspace_bytes=0)
    return (meta, moments, params) if return_fit else meta
