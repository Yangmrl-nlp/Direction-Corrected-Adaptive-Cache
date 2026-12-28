"""Current-defect refresh gate."""

import statistics


def rms(x):
    return x.float().square().mean().sqrt()


class DefectGate:
    def __init__(self, threshold=None, calibrated=False):
        self.threshold, self.calibrated = threshold, calibrated
        self.calibration = []

    def decide(self, real, predicted, sigma, step, forced):
        raw = float(rms(real - predicted) / rms(real).clamp_min(1e-8)) * max(0.0, sigma)
        if 1 <= step <= 4:
            self.calibration.append(raw)
        reference = statistics.median(self.calibration) if self.calibration else 1.0
        score = raw / max(reference, 1e-8) if self.calibrated else raw
        fired = not forced and self.threshold is not None and score >= self.threshold
        return bool(forced or fired), dict(
            raw=raw,
            score=score,
            reference=reference,
            threshold=self.threshold,
            calibrated=self.calibrated,
            fired=bool(fired),
        )
