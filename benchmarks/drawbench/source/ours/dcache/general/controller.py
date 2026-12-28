"""Experimental common gate/state transport orchestration for all backends."""

import importlib
import inspect
import functools
import time
import torch
from .core import DefectGate, StateTransport
from .native_gate import NativeGate, tensors


class Control:
    def __init__(self, pipe, backend):
        self.pipe, self.backend = pipe, backend
        self.model = pipe.model if backend == "wan" else pipe.transformer
        self.blocks = (
            list(self.model.blocks)
            if backend == "wan"
            else list(self.model.transformer_blocks)
        )
        if backend == "flux":
            self.blocks += list(self.model.single_transformer_blocks)
        self.Call = importlib.import_module(
            "dcache." + backend + ".general_adapter"
        ).BlockCall
        self.model_original = self.model.forward
        self.signature = inspect.signature(self.model_original)
        self.originals = [b.forward for b in self.blocks]
        self.active = False
        self.storage = "cuda:1" if backend == "h3" else "cuda:0"
        for layer, block in enumerate(self.blocks):

            def wrapped(*args, _layer=layer, **kwargs):
                return self.block(_layer, args, kwargs)

            block.forward = wrapped

        @functools.wraps(self.model_original)
        def forward(*args, **kwargs):
            if not self.active:
                return self.model_original(*args, **kwargs)
            kw = self.signature.bind(*args, **kwargs).arguments
            self.step, self.branch = (
                divmod(self.call, 2) if backend == "wan" else (self.call, 0)
            )
            self.sigma = (
                float(kw["t"][0]) / 1000
                if backend == "wan"
                else 1.0 - float(kw["timestep"][0])
                if backend == "h3"
                else float(pipe.scheduler.sigmas[self.step])
            )
            if backend == "h3":
                self.video = kw["video_indices"]
            self.full = self.mode in ("dense", "audit") or self.step in self.forced
            if self.branch:
                self.full = self.step_full[self.step]
            self.row = dict(
                step=self.step,
                branch=self.branch,
                sigma=self.sigma,
                full=self.full,
                computed_blocks=[],
                cached_blocks=[],
                corrections=[],
                training=[],
            )
            self.sync()
            start = time.perf_counter()
            out = self.model_original(*args, **kwargs)
            self.sync()
            self.row.update(seconds=time.perf_counter() - start, full=self.full)
            self.rows.append(self.row)
            self.step_full[self.step] = self.full
            self.call += 1
            print(
                "STEP",
                backend,
                self.mode,
                self.step,
                self.branch,
                "full",
                self.full,
                "seconds",
                round(self.row["seconds"], 3),
                flush=True,
            )
            return out

        self.model.forward = forward

    def sync(self):
        for i in range(2 if self.backend == "h3" else 1):
            torch.cuda.synchronize(i)

    def reset(self, mode, target=2, threshold=None, replay=None):
        self.active = True
        self.mode = mode
        self.call = 0
        self.target = target
        self.hist = {}
        self.transports = {}
        self.indices = {}
        self.rows = []
        self.step_full = {}
        self.audit = []
        self.last = 18 if self.backend == "h3" else 19
        self.forced = set(
            replay
            if replay is not None
            else [0, 1, 2, 3, 4, self.last]
            if mode.startswith("dynamic")
            else [0, 1, 2, 3, 4, 8, 12, 16, self.last]
        )
        self.window = 3 if mode.endswith("state3") else 1
        self.correct = "state" in mode
        calibrated = mode.startswith("dynamic_cal")
        self.gates = {b: DefectGate(threshold, calibrated) for b in range(2)}
        if mode != "native_gate_warm":
            self.native = {}
        else:
            assert self.native, "Warm native gate requires a preceding cold run"
            for cache in self.native.values():
                cache.clear_cache()

    def ids(self, layer, h):
        if layer not in self.indices:
            pool = (
                self.video
                if self.backend == "h3"
                else torch.arange(h.shape[1], device=h.device)
            )
            gen = torch.Generator(device=h.device).manual_seed(42)
            self.indices[layer] = pool[
                torch.randperm(len(pool), device=h.device, generator=gen)[:256]
            ]
        return self.indices[layer]

    def block(self, layer, args, kwargs):
        original = self.originals[layer]
        if not self.active:
            return original(*args, **kwargs)
        if self.mode == "dense":
            self.row["computed_blocks"].append(layer)
            return original(*args, **kwargs)
        if self.mode.startswith("native_gate"):
            if layer in (0, len(self.blocks) - 1):
                self.row["computed_blocks"].append(layer)
                return original(*args, **kwargs)
            key = (layer, self.branch)
            if key not in self.native:
                self.native[key] = NativeGate(
                    original,
                    self.storage,
                    defer_setup=self.mode == "native_gate_deferred",
                )
            cache = self.native[key]
            if self.full:
                out, stats = cache.full(*args, **kwargs)
                self.row["computed_blocks"].append(layer)
                self.row.setdefault("native_shell", []).append(
                    dict(layer=layer, **stats)
                )
                if stats["ready"] and stats["setup"]:
                    replay = cache.replay(*args, **kwargs)
                    assert all(
                        a.dtype == b.dtype and torch.equal(a, b)
                        for a, b in zip(tensors(out), tensors(replay))
                    ), (
                        "fresh native shell mismatch",
                        layer,
                        [
                            (a.dtype, b.dtype)
                            for a, b in zip(tensors(out), tensors(replay))
                        ],
                    )
                return out
            assert cache.cache, (
                "Cache boundary not populated: schedule another real evaluation before caching",
                layer,
                self.step,
            )
            self.row["cached_blocks"].append(layer)
            return cache.replay(*args, **kwargs)
        call = self.Call(self.blocks[layer], original, args, kwargs, layer)
        key = (layer, self.branch)
        ids = self.ids(layer, call.h)
        old = self.hist.get(key)
        if self.full or layer in (0, len(self.blocks) - 1):
            out, parts = call.native()
            self.row["computed_blocks"].append(layer)
            if (
                self.mode == "audit"
                and self.step == 2
                and layer in (0, 2, len(self.blocks) // 2, len(self.blocks) - 1)
            ):
                composed = call.compose(parts)
                exact = torch.equal(call.image(composed), call.image(out))
                self.audit.append(
                    dict(
                        layer=layer,
                        branch=self.branch,
                        compose_image_bitwise_equal=exact,
                    )
                )
                assert exact, self.audit[-1]
                if self.backend == "flux":
                    assert torch.equal(composed[0], out[0])
                del composed
            if layer == 0:
                if old is not None:
                    proposed, signal = self.gates[self.branch].decide(
                        call.residual(parts, ids),
                        call.residual(old["parts"], ids, sampled=True),
                        self.sigma,
                        self.step,
                        self.full,
                    )
                    self.row["front_signal"] = signal
                    # CFG follows the first (conditional) branch's decision so
                    # both branches have a coherent cache schedule.
                    if self.branch == 0:
                        self.full = proposed
                if self.full:
                    self.hist[key] = dict(parts=call.sample(parts, ids), step=self.step)
                return out
            if self.correct and layer == self.target:
                if key not in self.transports:
                    self.transports[key] = StateTransport(
                        call.h.shape[-1], call.h.device, self.window
                    )
                transport = self.transports[key]
                target = (
                    None
                    if old is None
                    else call.residual(parts, ids) - call.residual(old["parts"], ids)
                )
                stats = transport.observe(call.h, self.sigma, ids, target)
                self.row["training"].append(dict(layer=layer, **stats))
            if layer != len(self.blocks) - 1:
                self.hist[key] = dict(
                    parts={k: v.detach().to(self.storage) for k, v in parts.items()},
                    g=tuple(g.detach() for g in call.g),
                    step=self.step,
                )
            return out
        assert old is not None and old["step"] < self.step
        if self.mode == "fixed_frozen_gate":
            call.g = old["g"]
        out = call.compose(old["parts"])
        self.row["cached_blocks"].append(layer)
        if self.correct and layer == self.target:
            correction, stats = self.transports[key].correction(call.h, self.sigma)
            if correction is not None:
                image = call.image(out)
                # One common correction of the additive output. For H3 only
                # video tokens are modified; audio/text keep native gate reuse.
                if self.backend == "h3":
                    new = image.clone()
                    new[:, self.video] = (
                        image[:, self.video].float() + correction[:, self.video]
                    ).to(image.dtype)
                else:
                    new = (image.float() + correction).to(image.dtype)
                out = call.replace(out, new)
            self.row["corrections"].append(dict(layer=layer, **stats))
        return out

    def close(self):
        self.active = False
        self.model.forward = self.model_original
        for b, original in zip(self.blocks, self.originals):
            b.forward = original
        self.hist = {}
        self.transports = {}
