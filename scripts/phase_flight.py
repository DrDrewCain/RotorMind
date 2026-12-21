"""Causal retrieval of completed maneuvers under a change of horizontal heading."""

from __future__ import annotations
import numpy as np
from .online_motion import probabilities
from .stereo_flight import AXES

HZ = 20
LIMIT = 60 * HZ


class PhaseMemory:
    def __init__(self) -> None:
        self.track = np.empty((0, 3))
        self.age = 0.0
        self.trust = 0.0
        self.available = 0

    def predict(self, h: np.ndarray, prior: np.ndarray) -> np.ndarray:
        if (
            h.shape != (HZ + 1, 3)
            or not np.isfinite(h).all()
            or prior.shape != (7,)
            or not np.isfinite(prior).all()
            or (prior < 0).any()
            or not np.isclose(prior.sum(), 1)
        ):
            raise ValueError("Invalid velocity or base probability")
        if len(self.track) and not np.array_equal(h[0], self.track[-1]):
            raise ValueError("Motion discontinuity")
        if not len(self.track):
            self.track = h.copy()
        else:
            self.track = np.concatenate([self.track, h[1:]])[-(LIMIT + 2 * HZ) :]
        self.age = self.trust = 0.0
        self.available = max(0, len(self.track) - 2 * HZ)
        if not self.available:
            return prior.copy()
        # An origin always has 20 earlier and 20 later ticks in the observed prefix.
        idx = np.arange(self.available)
        samples = self.track[idx[:, None] + np.arange(0, HZ + 1, 2)]
        query = h[::2]
        motion = float(np.mean(np.sum((query - query.mean(axis=0)) ** 2, axis=1)))
        if motion < 0.025:
            return prior.copy()
        # The least-squares planar rotation is the phase of the complex dot product.
        horizontal = samples[:, :, 0] + 1j * samples[:, :, 2]
        target = query[:, 0] + 1j * query[:, 2]
        rotation = np.exp(1j * np.angle((horizontal.conj() * target).sum(axis=1)))
        horizontal *= rotation[:, None]
        residual = np.stack(
            [
                (horizontal - target).real,
                samples[:, :, 1] - query[:, 1],
                (horizontal - target).imag,
            ],
            axis=2,
        )
        weights = np.linspace(0.5, 1.5, len(query))
        error = np.mean(weights * np.sum(residual**2, axis=2), axis=1)
        error += 0.35 * np.sum((residual[:, -1] - residual[:, -5]) ** 2, axis=1)
        scale = float(np.mean(np.sum(query**2, axis=1)))
        distance = error / (0.04 + scale)
        best = int(distance.argmin())
        self.age = (len(self.track) - 1 - (best + HZ)) / HZ
        self.trust = float(0.98 * np.exp(-distance[best] / 0.095) * min(1.0, motion / 0.08))
        y = self.track[idx + 2 * HZ]
        future = (y[:, 0] + 1j * y[:, 2]) * rotation
        aligned = np.stack([future.real, y[:, 1], future.imag], axis=1)
        forecast = probabilities(-distance / 0.012) @ aligned
        scores = AXES @ forecast
        scores[0] = 0.25
        p = probabilities(scores / (0.035 + 0.04 * np.linalg.norm(forecast)))
        return np.asarray(self.trust * p + (1 - self.trust) * prior)


def align(history: np.ndarray, rows: list[dict]) -> list[dict]:
    model = PhaseMemory()
    result = []
    for h, r in zip(history, rows, strict=True):
        p = model.predict(h[21:].astype(np.float64), np.asarray(r["probabilities"]))
        result.append(
            {
                **r,
                "baseline": r["adaptive"],
                "adaptive": int(p.argmax()),
                "probabilities": p.tolist(),
                "age": model.age,
                "trust": model.trust,
                "available": model.available,
            }
        )
    return result
