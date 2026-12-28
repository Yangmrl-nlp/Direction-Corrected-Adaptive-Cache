"""Causal two-level cache scheduling, independent of model tensors and layer count.

Backends report dimensionless gate-reuse errors on real evaluations and a
cumulative dimensionless input-motion clock. No future output is consumed.
"""

import math
import statistics


class RiskScheduler:
    def __init__(
        self, layers, steps, threshold=3.0, warmup_fraction=0.25, global_quantile=0.5
    ):
        assert layers >= 3 and steps >= 3 and threshold > 0
        assert 0.5 <= global_quantile < 1
        self.global_quantile = global_quantile
        self.layers = layers
        self.steps = steps
        self.threshold = float(threshold)
        self.warmup = max(2, math.ceil(steps * warmup_fraction))
        self.clock = 0.0
        self.step = -1
        self.reference = None
        self.last = [None] * layers
        self.rate = [None] * layers
        self.calibration = {}
        self.decisions = []

    def observe(self, layer, error, refresh_anchor=True):
        """Called only after a real block evaluation at this step's input."""
        previous = self.last[layer]
        if error is not None:
            assert math.isfinite(error) and error >= 0
            distance = self.clock - (previous if previous is not None else self.clock)
            if distance > 1e-12:
                self.rate[layer] = error / distance
            if self.step < self.warmup:
                self.calibration[layer] = error
        if refresh_anchor:
            self.last[layer] = self.clock

    def decide(self, step, motion):
        assert step == self.step + 1 and math.isfinite(motion) and motion >= 0
        self.step = step
        self.clock += motion
        interior = list(range(1, self.layers - 1))
        if step < self.warmup:
            reason = "calibration"
            interval = None
            risk = []
        elif step == self.steps - 1:
            reason = "final_guard"
            interval = None
            risk = []
        else:
            if self.reference is None:
                self.reference = max(statistics.median(self.calibration.values()), 1e-8)
            risk = [
                (self.rate[layer] or 0.0)
                * (self.clock - self.last[layer])
                / self.reference
                for layer in interior
            ]
            if (
                statistics.median(risk)
                if self.global_quantile == 0.5
                else sorted(risk)[int(self.global_quantile * (len(risk) - 1))]
            ) >= self.threshold:
                reason = "global_risk"
                interval = None
            else:
                # Longest contiguous interval under both mean and peak-risk limits.
                # Equal-length alternatives prefer the lower total predicted risk.
                best = None
                limit = self.threshold / 2
                for a in range(len(interior)):
                    total = 0.0
                    peak = 0.0
                    for b in range(a, len(interior)):
                        total += risk[b]
                        peak = max(peak, risk[b])
                        length = b - a + 1
                        if total / length <= limit and peak <= 2 * limit:
                            key = (length, -total)
                            if best is None or key > best[0]:
                                best = (key, [interior[a], interior[b]])
                interval = best[1] if best is not None else None
                reason = "interval_risk" if interval else "no_safe_interval"
        cached = list(range(interval[0], interval[1] + 1)) if interval else []
        row = dict(
            step=step,
            reason=reason,
            full=not bool(cached),
            cache_interval=interval,
            cached_blocks=cached,
            computed_blocks=[
                layer for layer in range(self.layers) if layer not in cached
            ],
            motion=motion,
            clock=self.clock,
            reference=self.reference,
            predicted_risk=risk,
            threshold=self.threshold,
            warmup=self.warmup,
            global_quantile=self.global_quantile,
        )
        self.decisions.append(row)
        return row


def sample_input(tensor):
    flat = tensor.detach().reshape(-1)
    return flat[:: max(1, flat.numel() // 4096)][:4096].float().clone()


def progress_increment(current, previous, steps):
    if previous is None:
        return 0.0
    relative = float(
        (current - previous).square().mean().sqrt()
        / previous.square().mean().sqrt().clamp_min(1e-8)
    )
    # Normalized call progress captures conditioning change even with a static input.
    return relative + 1.0 / (steps - 1)
