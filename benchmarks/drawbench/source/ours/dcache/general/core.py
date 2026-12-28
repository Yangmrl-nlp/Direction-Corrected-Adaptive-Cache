"""Shared current-defect gate and causal multi-observation state transport.

No model names, layer types, native gate positions, token layouts or sparse
attention implementation occur here. Adapters supply an additive residual
evaluated with current modulation, including ungated additive branches.
"""

import statistics
import torch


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


class StateTransport:
    """Fit residual innovation from state displacement, using real past anchors.

    Retains one N x rank input sketch, not a second N x C hidden state. The
    regression is fitted only on previous complete evaluations. The newest
    complete interval is a temporal validation set BEFORE being admitted to
    the fit. Its held-out gain controls subsequent cached calls. No current
    query profile, dense reference or future feature enters prediction.
    """

    def __init__(self, channels, device, window=3, rank=8):
        generator = torch.Generator().manual_seed(42)
        self.projection = (
            torch.randint(0, 2, (channels, rank), generator=generator) * 2 - 1
        ).float().to(device) / channels**0.5
        self.window = window
        self.samples = []
        self.anchor = None
        self.fitted = None
        self.gain = 0.0

    def project(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            # Chunking bounds FP32 temporaries for long videos.
            return torch.cat(
                [chunk.float() @ self.projection for chunk in h[0].split(2048)], 0
            )

    def features(self, z, sigma):
        dz = z - self.anchor["z"]
        dt = torch.full_like(dz[:, :1], sigma - self.anchor["sigma"])
        return torch.cat([dz, dt], -1)

    @staticmethod
    def fit(samples):
        x, y = (torch.cat([s[j] for s in samples], 0).float() for j in (0, 1))
        scale = x.square().mean(0).sqrt().clamp_min(1e-6)
        z = x / scale
        gram = z.T @ z
        w = torch.linalg.solve(
            gram + 0.1 * len(z) * torch.eye(z.shape[1], device=z.device), z.T @ y
        )
        return scale, w

    @staticmethod
    def predict(x, fitted):
        scale, weight = fitted
        return (x.float() / scale).clamp(-3, 3) @ weight

    def observe(self, h, sigma, indices, target=None):
        with torch.autocast(device_type=h.device.type, enabled=False):
            z = self.project(h)
            stats = dict(past_intervals=len(self.samples), temporal_validation=False)
            if self.anchor is not None:
                assert target is not None
                x = self.features(z, sigma)[indices]
                y = target[0].float()
                if self.fitted is not None:
                    prediction = self.predict(x, self.fitted)
                    gains = torch.tensor([0.0, 0.25, 0.5, 1.0], device=h.device)
                    losses = (
                        (y[None] - gains[:, None, None] * prediction[None])
                        .square()
                        .mean((1, 2))
                    )
                    best = losses.argmin()
                    self.gain = (
                        float(gains[best])
                        if bool(losses[best] < 0.98 * losses[0])
                        else 0.0
                    )
                    stats.update(
                        temporal_validation=True,
                        gain=self.gain,
                        validation_base_mse=float(losses[0]),
                        validation_losses=losses.tolist(),
                        cosine=float(
                            (prediction * y).sum()
                            / (prediction.norm() * y.norm()).clamp_min(1e-20)
                        ),
                    )
                self.samples = (
                    self.samples + [(x.detach().clone(), y.detach().clone())]
                )[-self.window :]
                self.fitted = self.fit(self.samples)
            self.anchor = dict(z=z.detach(), sigma=sigma)
            return stats

    def correction(self, h, sigma):
        if self.fitted is None or self.gain == 0.0:
            return None, dict(gain=self.gain)
        with torch.autocast(device_type=h.device.type, enabled=False):
            features = self.features(self.project(h), sigma)
            correction = self.gain * self.predict(features, self.fitted)
            return correction[None], dict(
                gain=self.gain,
                clipped_fraction=float(
                    ((features / self.fitted[0]).abs() > 3).any(-1).float().mean()
                ),
                correction_rms=float(rms(correction)),
            )
