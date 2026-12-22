"""Learn changes in a frozen forecaster's opinion from measured training prefixes."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .flight_context import projected
from .flight_update import segments
from .harmonic_flight import Harmonic, evidence

BINS = (-6.0, -2.0, 0.0, 2.0, 6.0)
ARMS = ("outcome", "shifted", "aligned")


def lead_histories(series: Tensor) -> tuple[Tensor, Tensor]:
    """At 20 Hz, the teachers see +500 and +750 ms. Only used in training."""
    if series.shape != (len(series), 41, 6) or not series[:, 10:36].isfinite().all():
        raise ValueError("Expected a measured 20 Hz clip")
    return series[:, 10:31], series[:, 15:36]


def shifted(flights: list[str], hop: int) -> tuple[Tensor, Tensor]:
    """Half-turn within a recording. Use at least two seconds between anchors."""
    if hop not in (1, 20):
        raise ValueError("Unexpected training clock")
    indices = torch.arange(len(flights))
    valid = torch.zeros_like(indices, dtype=torch.bool)
    for a, z in segments(flights):
        delta = (z - a) // 2
        if delta * hop >= 40:
            indices[a:z] = indices[a:z].roll(-delta)
            valid[a:z] = True
    return indices, valid


def distribution(later: Tensor, base: Tensor) -> Tensor:
    """Interpolate logit changes onto bins. Common offsets carry no information."""
    if (
        later.shape != (len(base), 2, 7)
        or base.shape != (len(base), 7)
        or not later.isfinite().all()
        or not base.isfinite().all()
    ):
        raise ValueError("Expected two revisions of the same seven-way forecast")
    diff = later - base[:, None]
    diff = (diff - diff.mean(-1, keepdim=True)).clamp(BINS[0], BINS[-1])
    centers = base.new_tensor(BINS)
    high = torch.searchsorted(centers, diff).clamp(1, len(BINS) - 1)
    low = high - 1
    fraction = (diff - centers[low]) / (centers[high] - centers[low])
    result = base.new_zeros(*later.shape, len(BINS))
    result.scatter_(-1, low[..., None], (1 - fraction)[..., None])
    return result.scatter_(-1, high[..., None], fraction[..., None])


def forecast(base: Tensor, revisions: Tensor) -> Tensor:
    if (
        base.shape != (len(base), 4, 7)
        or revisions.shape != (len(base), 7, 10)
        or not revisions.isfinite().all()
    ):
        raise ValueError("Expected per-direction revision scores")
    prob = revisions.unflatten(-1, (2, 5)).softmax(-1)
    mean = (prob * revisions.new_tensor(BINS)).sum(-1)
    last = base[:, -1] + mean.mean(-1)
    return torch.cat((base[:, :3], last[:, None]), 1)


def objective(
    pred: Tensor, revisions: Tensor, target: Tensor, later: Tensor, prior: Tensor, valid: Tensor
) -> Tensor:
    terminal = F.cross_entropy(pred[:, -1], target)
    if valid.dtype != torch.bool or valid.shape != (len(pred),):
        raise ValueError("Bad teacher mask")
    if not valid.any():
        return terminal
    expected = distribution(later[valid], prior[valid]).detach()
    scores = revisions[valid].unflatten(-1, (2, 5)).transpose(1, 2)
    aux: Tensor = -(expected * scores.log_softmax(-1)).sum(-1).mean()
    return torch.add(terminal, aux, alpha=0.35)


def signals(x: Tensor, prior: Tensor) -> Tensor:
    if x.shape != (len(x), 1013) or not x.isfinite().all():
        raise ValueError("Expected original phase history only")
    wave = x[:, 740:].reshape(-1, 7, 3, 13)
    motion = projected(x[:, :110].reshape(-1, 11, 10))
    return torch.cat((motion, evidence(prior, x[:, 174:177], wave, "phase")), 2)


class Revision(Harmonic):
    """The fast and slow experts stay in the parent. Both share the timing head."""

    def __init__(self) -> None:
        super().__init__("phase")
        last = nn.Linear(48, 10)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.revision = nn.Sequential(
            nn.Linear(106, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), last
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        prior, q, k, z = super().estimate(x, expert)
        return forecast(prior, self.revision(signals(x, prior))), q, k, z
