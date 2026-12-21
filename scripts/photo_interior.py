"""Mask adjacent cube seams and learn a ranker from separated real views."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .panorama_match import edges
from .seam_transfer import balanced_logits, bank_loss
from .world_adapter import fingerprint


def crop(cubes: Tensor) -> Tensor:
    if cubes.ndim != 5 or cubes.shape[1:] != (6, 64, 64, 3) or cubes.dtype != torch.uint8:
        raise ValueError("Expected six raw RGB cube faces per observation")
    return cubes[:, :, 8:56, 8:56].contiguous()


def resize(inner: Tensor) -> Tensor:
    """Fixed-size parent only. Nearest samples inside the retained field of view."""
    if inner.shape[1:] != (6, 48, 48, 3):
        raise ValueError("Expected interior samples")
    index = (torch.arange(64) * 48 + 24) // 64
    return inner.index_select(2, index).index_select(3, index)


def _appearance(rgb: Tensor) -> Tensor:
    # Compare both chromaticity and texture at the same angular scale.
    r, g, b = rgb.unbind(-1)
    gray = (r + 2 * g + b) * 0.25
    low = F.avg_pool2d(gray, 5, 1, 2, count_include_pad=False)
    return torch.stack((gray, r - g, b - g, rgb.amax(-1) - rgb.amin(-1), (gray - low).abs()), -1)


def _stats(samples: Tensor) -> Tensor:
    """Robust distribution descriptors along the penultimate axis."""
    q = torch.quantile(samples, samples.new_tensor([0.1, 0.5, 0.9]), dim=-2)
    return torch.cat((samples.mean(-2), samples.std(-2, correction=0), *q.unbind()), -1)


def _reduce(delta: Tensor) -> Tensor:
    cost = torch.log1p(delta.abs())
    return torch.cat((cost.amin(2), cost.mean(2), cost.amax(2)), dim=-1)


def _bands(views: Tensor, face: int) -> tuple[Tensor, Tensor]:
    """Four aligned sectors per side at successive depths inside the crop."""
    bands = []
    for k in (0, 2, 4, 6, 8, 10):
        width = 48 - 2 * k
        a, b = edges(views[:, :, k : k + width, k : k + width], face)
        bands.append(torch.stack([a, b]).unflatten(-2, (4, width // 4)))
    raw = torch.cat(bands, -2)
    stats = _stats(raw)
    return stats[0], stats[1]


@torch.no_grad()
def compare(cubes: Tensor) -> Tensor:
    views = _appearance(crop(cubes).float())
    global_stats = _stats(views.flatten(2, 3))
    features = []
    for face in range(6):
        rest = [k for k in range(6) if k != face]
        visible = global_stats[:, rest]
        whole = _reduce(visible[:, None] - global_stats[None, :, face, None])
        a, b = _bands(views, face)
        difference = torch.log1p((a[:, None] - b[None]).abs()).mean(3)
        # Pool over neighbours, keeping both typical and best agreement.
        features.append(
            torch.cat((whole, difference.amin(2), difference.mean(2), difference.amax(2)), dim=-1)
        )
    return torch.stack(features)


def head(x: Tensor) -> nn.Module:
    return nn.Sequential(nn.Linear(x.size(-1), 48), nn.SiLU(), nn.Linear(48, 1))


@torch.no_grad()
def predict(net: nn.Module, x: Tensor) -> Tensor:
    return balanced_logits(net(x).squeeze(-1))


def fit(net: nn.Module, banks: list[Tensor], steps: int, lr: float) -> Iterator[dict]:
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for step in range(steps):
        x = banks[step % len(banks)]
        opt.zero_grad(set_to_none=True)
        z = net(x).squeeze(-1)
        loss = bank_loss(z)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        yield dict(step=step + 1, loss=float(loss.detach()), hash=fingerprint(net))


def shadow(net: nn.Module, update: Tensor) -> dict:
    before = fingerprint(net)
    events = list(fit(net, [update], 8, 0.0003))
    if before == events[-1]["hash"]:
        raise ValueError("Adaptation did not change the ranker")
    return dict(before=before, after=events[-1]["hash"], events=events)
