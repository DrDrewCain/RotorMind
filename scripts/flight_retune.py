"""Update the motion embedding inside the four-heading flight predictor."""

from __future__ import annotations
from copy import deepcopy

import torch
from torch import Tensor
from torch.nn import functional as F

from .compass_flight import turn
from .context_trial import refresh_latent
from .flight_dynamics import Dynamics, inputs
from .flight_lift import Lift, SPATIAL, STATE
from .motion_experts import route

RULES = ("locked", "direct", "joint")
RAW = 21 * 6


def alignment(motion: Dynamics, teacher: Dynamics, h: Tensor, future: Tensor) -> Tensor:
    """Supervise a route-free rollout with a frozen encoding of the next second."""
    if future.shape != h.shape or not future.isfinite().all():
        raise ValueError("Missing next second of measured motion")
    with torch.no_grad():
        target = teacher.encoder(inputs(future))
        velocity = future[:, 5::5, :3].asinh()
    _, path, predicted = motion.rollout(h, h.new_zeros(len(h), 4, 25))
    return F.smooth_l1_loss(path[:, -1], target, beta=0.2) + F.smooth_l1_loss(
        predicted.asinh(), velocity, beta=0.2
    )


class Retuned(Lift):
    def __init__(self, parent: Lift, encoder: Dynamics, mode: str) -> None:
        if mode not in RULES:
            raise ValueError("Unknown encoder treatment")
        super().__init__()
        self.load_state_dict(parent.state_dict())
        self.motion = deepcopy(encoder)
        self.eval().requires_grad_(False)
        self.lift.requires_grad_(True)
        self.motion.encoder.requires_grad_(mode != "locked")

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), SPATIAL + STATE + RAW):
            raise ValueError("Expected a causal flight prefix with all four views")
        h = x[:, -RAW:].reshape(-1, 21, 6)
        if not h.isfinite().all() or not torch.equal(route(h), expert):
            raise ValueError("Inconsistent routing or missing measurements")
        views = torch.stack([turn(h.reshape(-1, 3), i).reshape_as(h) for i in range(4)], 1)
        frames = refresh_latent(self.motion, x[:, :740].reshape(-1, 4, 185), views.flatten(0, 1))
        obs = torch.cat([frames.flatten(1), x[:, 740:-RAW]], 1)
        return super().estimate(obs, expert)
