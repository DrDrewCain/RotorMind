"""Learn to reuse errors from completed maneuvers in the current flight."""

from __future__ import annotations
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .instrument_motion import AXES
from .flight_update import STEPS_PER_CLIP, segments


def windows(series: Tensor, ids: list[str], stride: int) -> Tensor:
    if stride not in (1, 20) or series.shape != (len(ids), 41, 6):
        raise ValueError("Unknown training clock")
    offsets = torch.arange(STEPS_PER_CLIP) * stride
    runs = []
    for a, b in segments(ids):
        if b - a <= stride:
            continue
        if not torch.equal(series[a : b - stride, 20:, :3], series[a + stride : b, :21, :3]):
            raise ValueError("Broken one-second clock")
        if b - a > int(offsets[-1]):
            runs.append(torch.arange(a, b - int(offsets[-1]))[:, None] + offsets)
    if not runs:
        raise ValueError("No complete training clips")
    return torch.cat(runs)


def projected(obs: Tensor) -> Tensor:
    """Acceleration perpendicular to body up includes unmodeled forces and sensor error."""
    v = obs[:, :, :3].sinh()
    up = F.normalize(obs[:, :, 7:], dim=-1)
    vertical = v.new_tensor([0, 1, 0])
    a = v.diff(dim=1, prepend=v[:, :1]) * 10
    force = a + 9.81 * vertical
    residual = force - (force * up).sum(-1, keepdim=True) * up
    # A derivative requires two velocity samples.
    residual = residual[:, 1:]
    r = torch.cat([torch.zeros_like(a[:, :1]), residual], 1)
    physical = torch.cat(
        [obs[:, :, :3], (v - v[:, -1:]).asinh(), 3 * (up - vertical), a.asinh(), r.asinh()], 1
    )
    axes = AXES.to(v)
    views = axes @ physical.transpose(1, 2)
    kind = torch.stack([axes[:, 1], axes[:, 1].abs(), axes.norm(dim=1)], 1)
    return torch.cat([views, kind.expand(len(v), -1, -1)], 2)


class Context(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(174, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(0.12),
                nn.Linear(128, 48),
                nn.SiLU(),
            )
            for _ in range(2)
        )
        self.axis = nn.Sequential(nn.Linear(58, 64), nn.SiLU(), nn.Linear(64, 48))
        self.readout = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 36))

    def representation(self, x: Tensor, expert: Tensor) -> Tensor:
        if (
            x.shape != (len(x), 174)
            or expert.shape != (len(x),)
            or not ((expert == 0) | (expert == 1)).all()
        ):
            raise ValueError("Invalid observations or routing")
        common = x.new_empty(len(x), 48)
        for i, net in enumerate(self.experts):
            mask = expert == i
            if mask.any():
                common[mask] = net(x[mask])
        view = self.axis(projected(x[:, :110].reshape(-1, 11, 10)))
        return torch.cat([view, common[:, None].expand(-1, 7, -1)], 2)

    def forward(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z = self.readout(self.representation(x, expert))
        logit, q, k = z.split([4, 16, 16], dim=2)
        return logit.transpose(1, 2), F.normalize(q, dim=2), F.normalize(k, dim=2)


def update(
    base: Tensor,
    q: Tensor,
    k: Tensor,
    past: Tensor,
    learned: bool,
    *,
    episodes: Tensor | None = None,
) -> Tensor:
    """past[t] resolves forecast t-1. An empty memory contributes zero."""
    n, t = base.shape[:2]
    if (
        t < 1
        or t > STEPS_PER_CLIP
        or base.shape != (n, t, 4, 7)
        or past.shape != (n, t, 4)
        or q.shape != (n, t, 7, 16)
        or q.shape != k.shape
    ):
        raise ValueError("Invalid flight context")
    if t == 1:
        return base
    error = F.one_hot(past[:, 1:], 7) - base[:, :-1].softmax(-1)
    values = error.transpose(2, 3).flatten(1, 2)
    if learned:
        scores = 8 * (q.flatten(1, 2) @ k[:, :-1].flatten(1, 2).transpose(1, 2))
    else:
        # Equal weight on previous errors for the same direction only.
        scores = torch.eye(7, device=q.device).repeat(t, t - 1).log().expand(n, -1, -1)
    clock = torch.arange(t, device=q.device).repeat_interleave(7)
    scores = scores.masked_fill(clock[:, None] <= clock[None, :-7], -torch.inf)
    if episodes is not None:
        if episodes.shape != (n, t):
            raise ValueError("Mismatched flight boundaries")
        # A packed clip can visit the same aircraft more than once. Distinguish runs.
        run = (
            episodes.diff(dim=1, prepend=episodes[:, :1])
            .ne(0)
            .cumsum(1)
            .repeat_interleave(7, dim=1)
        )
        scores = scores.masked_fill(run[:, :, None] != run[:, None, :-7], -torch.inf)
    # Include a null entry so the first decision has a finite denominator.
    weights = F.pad(scores, (0, 1)).softmax(-1)[:, :, :-1]
    correction = (weights @ values).view(n, t, 7, 4).transpose(2, 3)
    return base + 3 * correction
