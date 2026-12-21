"""Pool a flight prediction over four coordinate frames around gravity."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .direction_chain import observe
from .dynamics_trial import Bank, Dynamics
from .force_flight import Force, history
from .motion_experts import route


def turn(v: Tensor, i: int) -> Tensor:
    if v.shape[-1] != 3:
        raise ValueError("Expected 3D vectors")
    for _ in range(i % 4):
        x, y, z = v.unbind(-1)
        v = torch.stack((z, y, -x), -1)
    return v


def turn_ids(i: int) -> Tensor:
    """Map each original class to its index after i quarter turns."""
    ids = torch.arange(7)
    for _ in range(i % 4):
        ids = ids[[0, 6, 5, 3, 4, 1, 2]]
    return ids


def world_frame(z: Tensor, i: int) -> Tensor:
    if z.shape[-1] != 8:
        raise ValueError("Expected up, axial scalars and transverse change")
    return torch.cat([turn(z[..., :3], -i), z[..., 3:5], turn(z[..., 5:], -i)], -1)


@torch.no_grad()
def compass_inputs(h: Tensor, encoder: Dynamics) -> tuple[Tensor, Tensor]:
    if h.shape != (len(h), 21, 6) or not h.isfinite().all():
        raise ValueError("Expected one measured second of flight")
    views = []
    for i in range(4):
        measured = turn(h.reshape(-1, 3), i).reshape_as(h)
        x, _ = observe(Bank(measured, h.new_empty(0), [""] * len(h)), encoder)
        views.append(torch.cat([x, history(measured)], 1))
    return torch.cat(views, 1), route(h)


class Compass(Force):
    """Share weights and expert assignment across headings, then update once."""

    def __init__(self, pooled: bool) -> None:
        super().__init__("learned")
        self.pooled = pooled

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), 4 * 185):
            raise ValueError("Expected four aligned motion histories")
        if not self.pooled:
            return super().estimate(x[:, :185], expert)
        logits, q, k, z = super().estimate(x.reshape(-1, 185), expert.repeat_interleave(4))
        indices = [turn_ids(i).to(x.device) for i in range(4)]

        def pool(v: Tensor, dim: int) -> Tensor:
            return torch.stack(
                [v[i::4].index_select(dim, idx) for i, idx in enumerate(indices)]
            ).mean(0)

        return (
            pool(logits, -1),
            normalize(pool(q, 1), dim=-1),
            normalize(pool(k, 1), dim=-1),
            torch.stack([world_frame(z[i::4], i) for i in range(4)]).mean(0),
        )
