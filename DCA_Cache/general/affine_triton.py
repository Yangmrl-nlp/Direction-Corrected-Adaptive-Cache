"""Triton implementation of the full-cache ridge fit and in-place update."""

import torch
import triton
import triton.language as tl


@triton.jit
def _coefficients(
    M, P, C: tl.constexpr, B: tl.constexpr, SHARED: tl.constexpr, RIDGE: tl.constexpr
):
    c = tl.arange(0, B)
    variance = tl.load(M + c, mask=c < C, other=0)
    ridge = RIDGE * tl.maximum(tl.sum(variance, 0) / C, 1.0e-12)
    cov = tl.load(M + C + c, mask=c < C, other=0)
    mx = tl.load(M + 2 * C + c, mask=c < C, other=0)
    md = tl.load(M + 3 * C + c, mask=c < C, other=0)
    if SHARED:
        beta = tl.sum(cov, 0) / (tl.sum(variance, 0) + C * ridge)
    else:
        beta = cov / (variance + ridge)
    bias = md - beta * mx
    tl.store(P + c, beta, mask=c < C)
    tl.store(P + C + c, bias, mask=c < C)


@triton.jit(do_not_specialize=["N"])
def _bake(V, P, N, C: tl.constexpr, GAIN: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    c = i % C
    value = tl.load(V + i, mask=i < N, other=0).to(tl.float32)
    beta = tl.load(P + c)
    bias = tl.load(P + C + c)
    result = value + GAIN * (beta * value + bias)
    tl.store(V + i, result, mask=i < N)


@triton.jit
def _pair_partials(
    OLD,
    NEW,
    PART,
    N: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    r = tile * R + tl.arange(0, R)
    c = tl.program_id(1) * B + tl.arange(0, B)
    ids = r * N // S
    mask = (r[:, None] < S) & (c[None, :] < C)
    x = tl.load(OLD + ids[:, None] * C + c[None, :], mask=mask, other=0).to(tl.float32)
    y = tl.load(NEW + ids[:, None] * C + c[None, :], mask=mask, other=0).to(tl.float32)
    e = y - x
    count = tl.minimum(R, S - tile * R)
    mx = tl.sum(x, 0) / count
    me = tl.sum(e, 0) / count
    xc = tl.where(r[:, None] < S, x - mx[None, :], 0.0)
    ec = tl.where(r[:, None] < S, e - me[None, :], 0.0)
    vx = tl.sum(xc * xc, 0)
    cov = tl.sum(xc * ec, 0)
    slot = tile * C + c
    tl.store(PART + slot, mx, mask=c < C)
    tl.store(PART + K * C + slot, me, mask=c < C)
    tl.store(PART + 2 * K * C + slot, vx, mask=c < C)
    tl.store(PART + 3 * K * C + slot, cov, mask=c < C)


@triton.jit
def _merge_partials(
    PART,
    M,
    S: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    B: tl.constexpr,
):
    k = tl.arange(0, BK)
    c = tl.program_id(0) * B + tl.arange(0, B)
    mask = (k[:, None] < K) & (c[None, :] < C)
    slot = k[:, None] * C + c[None, :]
    mx = tl.load(PART + slot, mask=mask, other=0)
    me = tl.load(PART + K * C + slot, mask=mask, other=0)
    vx = tl.load(PART + 2 * K * C + slot, mask=mask, other=0)
    cov = tl.load(PART + 3 * K * C + slot, mask=mask, other=0)
    weights = tl.where(k < K, tl.minimum(R, S - k * R), 0).to(tl.float32)
    gx = tl.sum(mx * weights[:, None], 0) / S
    ge = tl.sum(me * weights[:, None], 0) / S
    dx = mx - gx[None, :]
    variance = tl.sum(vx + weights[:, None] * dx * dx, 0) / S
    covariance = (
        tl.sum(cov + weights[:, None] * (mx - gx[None, :]) * (me - ge[None, :]), 0) / S
    )
    tl.store(M + c, variance, mask=c < C)
    tl.store(M + C + c, covariance, mask=c < C)
    tl.store(M + 2 * C + c, gx, mask=c < C)
    tl.store(M + 3 * C + c, ge, mask=c < C)


def prepare_cuda(old, current, strength, return_fit, ridge):
    c = current.shape[-1]
    n = current.numel() // c
    s = n
    r = 256
    k = triton.cdiv(s, r)
    partial = torch.empty(4, k, c, device=current.device, dtype=torch.float32)
    moments = torch.empty(4, c, device=current.device, dtype=torch.float32)
    params = torch.empty(2, c, device=current.device, dtype=torch.float32)
    with torch.cuda.device(current.device):
        _pair_partials[(k, triton.cdiv(c, 64))](
            old, current, partial, n, c, s, k, r, 64, num_warps=8
        )
        _merge_partials[(triton.cdiv(c, 32),)](
            partial, moments, s, c, k, r, triton.next_power_of_2(k), 32
        )
        _coefficients[(1,)](moments, params, c, triton.next_power_of_2(c), False, ridge)
        _bake[(triton.cdiv(current.numel(), 1024),)](
            current, params, current.numel(), c, strength, 1024
        )
    meta = dict(
        rows=s,
        full_rows=n,
        workspace_bytes=sum(
            t.numel() * t.element_size() for t in (partial, moments, params)
        ),
    )
    if return_fit:
        return meta, moments, params
    return meta
