"""Current first-block evidence for a causal cache-refresh threshold.

The first block is already evaluated by the native backbone. Its current
branches serve as a cheap sensor, not as ground truth for deeper blocks.
All tensors below are fixed sampled video tokens, never dense reference runs.
"""

import math


class FrontObserver:
    def __init__(self, threshold=None):
        if threshold is not None and (not math.isfinite(threshold) or threshold <= 0):
            raise ValueError("threshold must be finite and positive")
        self.threshold = threshold
        self.anchor = None
        self.previous = None
        self.previous_delta = None
        self.reference = None

    def observe(self, step, full, a, m, ga, gm, output, influence=1.0):
        if not math.isfinite(influence) or influence < 0:
            raise ValueError("influence must be finite and nonnegative")
        # Detaching/cloning only the selected tokens leaves native math intact.
        current = (a.detach().float(), m.detach().float())
        real = ga.float() * current[0] + gm.float() * current[1]

        def rms(v):
            return v.square().mean().sqrt()

        row = dict(step=step, threshold=self.threshold, forced_full=bool(full))
        error = None
        if self.anchor is not None:
            old = ga.float() * self.anchor[1][0] + gm.float() * self.anchor[1][1]
            error = float(rms(real - old) / rms(real).clamp_min(1e-8))
            row.update(
                anchor_step=self.anchor[0],
                relative_residual_error=error,
                relative_output_error=float(
                    rms(real - old) / rms(output.float()).clamp_min(1e-8)
                ),
            )
            if self.reference is not None:
                row["error_in_calibration_units"] = error / max(self.reference, 1e-8)
        if self.previous is not None:
            delta = real - ga.float() * self.previous[0] - gm.float() * self.previous[1]
            row["adjacent_relative_change"] = float(
                rms(delta) / rms(real).clamp_min(1e-8)
            )
            if self.previous_delta is not None:
                row["change_cosine"] = float(
                    (delta * self.previous_delta).sum()
                    / (delta.norm() * self.previous_delta.norm()).clamp_min(1e-12)
                )
            self.previous_delta = delta.detach().clone()
        self.previous = tuple(x.clone() for x in current)
        score = error * influence if error is not None else None
        row.update(influence=influence, score=score)
        fired = (
            not full
            and score is not None
            and self.threshold is not None
            and score >= self.threshold
        )
        if full or fired:
            if self.reference is None or step < 5:
                self.reference = error
            self.anchor = (step, tuple(x.clone() for x in current))
        row.update(
            fired=bool(fired),
            full=bool(full or fired),
            calibration_reference=self.reference,
        )
        return row
