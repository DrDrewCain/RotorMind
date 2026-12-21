"""Route-free one-second prediction with causal, per-stream expert weighting."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn import functional as F

from .flight_jepa import MotionJEPA, observation
from .train_flight import directions


def hypotheses(old: Tensor, now: Tensor, jepa: MotionJEPA) -> Tensor:
    """Predictions use two observations, no clock, file identity or future samples."""
    x = observation(old, now)
    velocity, displacement, recent = x[:3]
    # The two analytic experts may disagree during braking or a turn.
    inertia = directions(velocity[None])
    extrapolated = directions((velocity + recent * 2)[None])
    hard = F.one_hot(torch.cat([inertia, extrapolated]), 7).float()
    # Smooth the point masses to preserve alternatives after a single surprise.
    steady = hard * 0.90 + 0.10 / 7
    learned = jepa(x[None]).softmax(-1)
    # Low-pass reading for a noisy hover or a steady leg.
    smooth = directions((0.65 * velocity + 0.35 * displacement)[None])
    filtered = 0.90 * F.one_hot(smooth, 7).float() + 0.10 / 7
    return torch.cat([learned, steady, filtered])


@dataclass
class Router:
    """Discount recent mistakes and share mass so an expert can recover."""

    weights: Tensor = field(default_factory=lambda: torch.tensor([0.55, 0.20, 0.1, 0.15]))
    pending: Tensor | None = None
    updates: int = 0
    rate: float = 0.65
    share: float = 0.02

    def __post_init__(self) -> None:
        if not 0 < self.rate <= 10 or not 0 <= self.share <= 1:
            raise ValueError("Invalid adaptation parameters")

    def issue(self, candidates: Tensor) -> int:
        if self.pending is not None:
            raise ValueError("Resolve the preceding forecast before issuing another")
        if (
            candidates.shape != (4, 7)
            or not candidates.isfinite().all()
            or (candidates < 0).any()
            or not torch.allclose(candidates.sum(1), torch.ones(4))
        ):
            raise ValueError("Invalid direction distributions")
        self.pending = candidates.detach().clone()
        return int((self.weights @ self.pending).argmax())

    def resolve(self, label: int) -> None:
        if self.pending is None or not 0 <= label < 7:
            raise ValueError("No outstanding forecast or invalid outcome")
        # Bounded Brier loss. Fixed share prevents permanent expert starvation.
        target = F.one_hot(torch.tensor(label), 7)
        cost = (self.pending - target).square().sum(1)
        self.weights = (1 - self.share) * (self.weights.log() - self.rate * cost).softmax(
            0
        ) + self.share / 4
        self.pending = None
        self.updates += 1


@torch.no_grad()
def forecast(rows: Tensor, model: MotionJEPA) -> list[dict]:
    if rows.ndim != 2 or rows.shape[1] != 9 or len(rows) < 3 or not rows.isfinite().all():
        raise ValueError("Expected complete telemetry")
    router = Router()
    events = []
    for i in range(1, len(rows) - 1):
        votes = hypotheses(rows[i - 1], rows[i], model)
        prediction = router.issue(votes)
        prior = router.weights.tolist()
        # Only after choosing a direction may the following observation be read.
        label = int(directions(rows[i + 1 : i + 2, 3:6]))
        router.resolve(label)
        events.append(
            dict(
                t=i + 1,
                predicted=prediction,
                actual=label,
                jepa=int(votes[0].argmax()),
                persistence=int(votes[1].argmax()),
                before=prior,
                after=router.weights.tolist(),
            )
        )
    return events
