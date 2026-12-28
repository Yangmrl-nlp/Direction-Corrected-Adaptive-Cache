"""Native feature replay + current-front refresh + full-cache calibration.

Full refreshes calibrate stored expensive features; replay has no extra queries.
Native feature discovery and first-block refresh observations remain unchanged.
"""

import functools
import importlib
import inspect
import time
import torch
from .native_gate import NativeGate, tensors
from .core import DefectGate
from .full_cache_affine import prepare_cache


class Control:
    def __init__(self, pipe, backend):
        module = importlib.import_module("dcache." + backend + ".stack_adapter")
        self.interface = module.Interface(pipe)
        self.Call = module.BlockCall
        self.model = self.interface.model
        self.blocks = self.interface.blocks
        self.originals = [b.forward for b in self.blocks]
        self.model_original = self.model.forward
        self.signature = inspect.signature(self.model_original)
        self.active = False
        for layer, block in enumerate(self.blocks):

            def wrapped(*args, _layer=layer, **kwargs):
                return self.block(_layer, args, kwargs)

            block.forward = wrapped

        @functools.wraps(self.model_original)
        def forward(*args, **kwargs):
            if not self.active:
                return self.model_original(*args, **kwargs)
            kw = self.signature.bind(*args, **kwargs).arguments
            self.step, self.branch, self.sigma = self.interface.conditions(
                kw, self.call
            )
            self.full = (
                self.mode in ("dense", "stack_audit") or self.step in self.forced
            )
            if self.branch:
                self.full = self.step_full[self.step]
            self.row = dict(
                step=self.step,
                branch=self.branch,
                sigma=self.sigma,
                full=self.full,
                computed_blocks=[],
                cached_blocks=[],
                profiles=[],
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
        for i in range(self.interface.devices):
            torch.cuda.synchronize(i)

    def reset(
        self, mode, target=None, threshold=0.1, replay=None, strength=0.25, ridge=0.1
    ):
        assert mode in (
            "dense",
            "stack_audit",
            "stack_dynamic",
            "stack_dynamic_gate",
            "stack_replay_gate",
            "stack_replay_corrected",
            "stack_manual",
        )
        self.active = True
        self.mode, self.target = mode, target
        if mode == "stack_audit":
            assert target is not None and 0 < target < len(self.blocks) - 1
        self.call = 0
        self.last = self.interface.calls - 1
        self.forced = set(replay if replay is not None else [0, 1, 2, 3, 4, self.last])
        self.dynamic = mode in ("stack_dynamic", "stack_dynamic_gate")
        self.correct = mode in ("stack_dynamic", "stack_replay_corrected")
        self.strength = strength
        self.ridge = ridge
        self.calibration_events = []
        self.max_workspace_bytes = 0
        self.max_retained_old_bytes = 0
        self.manual = mode == "stack_manual"
        self.gate = DefectGate(threshold if self.dynamic else None)
        self.native, self.front, self.hist = {}, {}, {}
        self.rows, self.audit, self.step_full = [], [], {}
        self.order = None

    def indices(self, call):
        if self.order is None:
            pool = self.interface.tokens(call.h)
            gen = torch.Generator(device=pool.device).manual_seed(42)
            shuffled = pool[
                torch.randperm(len(pool), device=pool.device, generator=gen)
            ]
            assert len(shuffled) > 64 and call.h.shape[0] == 1
            self.ids = shuffled[:64]
            self.order = torch.cat([self.ids, pool[~torch.isin(pool, self.ids)]])
        return self.ids

    def block(self, layer, args, kwargs):
        original = self.originals[layer]
        if not self.active:
            return original(*args, **kwargs)
        if self.mode == "dense" or layer == len(self.blocks) - 1:
            self.row["computed_blocks"].append(layer)
            return original(*args, **kwargs)

        key = (layer, self.branch)
        # Model-specific probes are used only by the unchanged front observer,
        # the explicit native audit, and the historical manual-gate comparison.
        need_call = (
            layer == 0
            or (layer == self.target and self.mode == "stack_audit")
            or self.manual
        )
        call = (
            self.Call(self.blocks[layer], original, args, kwargs, layer)
            if need_call
            else None
        )
        if call is not None:
            self.indices(call)

        if layer == 0:
            out, parts = call.native()
            self.row["computed_blocks"].append(layer)
            current = call.residual(parts, self.ids)
            anchor = self.front.get(self.branch)
            if anchor is not None:
                predicted = call.residual(anchor["parts"], self.ids, sampled=True)
                proposed, signal = self.gate.decide(
                    current,
                    predicted,
                    self.sigma,
                    self.step,
                    self.full or self.branch != 0,
                )
                signal["anchor_step"] = anchor["step"]
                self.row["front_signal"] = signal
                if self.branch == 0:
                    self.full = proposed
            if self.full:
                self.front[self.branch] = dict(
                    step=self.step, parts=call.sample(parts, self.ids)
                )
            return out

        if not self.manual and key not in self.native:
            self.native[key] = NativeGate(
                original, self.interface.storage, defer_setup=True
            )
        cache = self.native.get(key)
        if self.full:
            # Retain the actual prior cache before native capture replaces it.
            old = (
                self.cut_values(cache)
                if self.correct and 4 <= self.step < self.last
                else {}
            )
            if self.manual:
                out, parts = call.native()
            elif call is not None:
                records = []

                def record_full(*a, **kw):
                    value, stat = cache.full(*a, **kw)
                    records.append(stat)
                    return value

                call.original = record_full
                out, parts = call.native()
                assert len(records) == 1
                self.row.setdefault("native_shell", []).append(
                    dict(layer=layer, **records[0])
                )
            else:
                out, stat = cache.full(*args, **kwargs)
                self.row.setdefault("native_shell", []).append(
                    dict(layer=layer, **stat)
                )
            self.row["computed_blocks"].append(layer)
            if self.mode == "stack_audit" and self.step == 2:
                if cache.cache:
                    predicted = cache.replay(*args, **kwargs)
                    assert all(
                        a.dtype == b.dtype and torch.equal(a, b)
                        for a, b in zip(tensors(out), tensors(predicted))
                    )
                if layer == self.target:
                    _, sparse = call.sparse(self.ids)
                    real = call.residual(parts, self.ids)
                    rel = float((sparse - real).norm() / real.norm().clamp_min(1e-20))
                    assert rel < 0.03, ("sparse residual mismatch", rel)
                    self.audit.append(
                        dict(
                            step=self.step,
                            branch=self.branch,
                            layer=layer,
                            sparse_relative_l2=rel,
                        )
                    )
            if self.manual:
                self.hist[key] = [
                    dict(
                        step=self.step,
                        parts={
                            n: v.detach().to(self.interface.storage, copy=True)
                            for n, v in parts.items()
                        },
                    )
                ]
            if old:
                new = self.cut_values(cache)
                assert old.keys() == new.keys(), (
                    "Cache-boundary change requires a fresh anchor"
                )
                self.max_retained_old_bytes = max(
                    self.max_retained_old_bytes,
                    sum(v.numel() * v.element_size() for v in old.values()),
                )
                for cut, value in new.items():
                    previous = old.pop(cut)
                    meta = prepare_cache(
                        previous, value, strength=self.strength, ridge=self.ridge
                    )
                    self.max_workspace_bytes = max(
                        self.max_workspace_bytes, meta["workspace_bytes"]
                    )
                    self.calibration_events.append(
                        dict(
                            step=self.step,
                            branch=self.branch,
                            layer=layer,
                            calibration_strength=self.strength,
                            ridge_coefficient=self.ridge,
                            ordinal=cut[0],
                            native_operation=cut[1],
                            position=cut[2],
                            shape=list(value.shape),
                            samples=meta["rows"],
                            full_rows=meta["full_rows"],
                            updated=True,
                            workspace_bytes=meta["workspace_bytes"],
                            old_anchor="actual previously stored cache, possibly already calibrated",
                        )
                    )
                    del previous
            return out

        self.row["cached_blocks"].append(layer)
        if self.manual:
            assert self.hist[key][-1]["step"] < self.step
            return call.compose(self.hist[key][-1]["parts"])
        return cache.replay(*args, **kwargs)

    @staticmethod
    def cut_values(cache):
        if cache is None or not cache.cache:
            return {}
        return {
            (ordinal, spec["name"], position): cache.cache[slot]
            for ordinal, spec in cache.plan.cuts.items()
            for position, slot in spec["outputs"]
        }

    def close(self):
        self.active = False
        self.model.forward = self.model_original
        for b, original in zip(self.blocks, self.originals):
            b.forward = original
        self.native, self.hist, self.front = {}, {}, {}
