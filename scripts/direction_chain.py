"""Marginalize unknown intermediate velocity directions over one second."""

from __future__ import annotations
from typing import NamedTuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics, start
from .flight_recall import report
from .motion_experts import SEED, features, route
from .train_flight import directions

ARMS = ("direct", "chain", "expanded")


def propagate(matrix: Tensor, now: Tensor, chain: bool) -> Tensor:
    if matrix.shape != (len(now), 4, 7, 7):
        raise ValueError("Expected four seven-way transitions")
    start_state = F.one_hot(now, 7).to(matrix.dtype)
    state = start_state
    result = []
    for step in matrix.unbind(1):
        state = ((state if chain else start_state)[:, None] @ step).squeeze(1)
        result.append(state)
    return torch.stack(result, 1)


class Prediction(NamedTuple):
    prob: Tensor
    transition: Tensor
    velocity: Tensor
    chain: bool


class Chain(nn.Module):
    axes: Tensor

    def __init__(self, chain: bool) -> None:
        super().__init__()
        self.chain = chain
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(174, 144),
                nn.LayerNorm(144),
                nn.SiLU(),
                nn.Dropout(0.12),
                nn.Linear(144, 96),
                nn.SiLU(),
                nn.Linear(96, 4 * 7 * 7 + 12),
            )
            for _ in range(2)
        )
        self.axis = nn.Sequential(nn.Linear(36, 48), nn.SiLU(), nn.Linear(48, 4))
        self.register_buffer(
            "axes",
            torch.tensor(
                [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                dtype=torch.float32,
            ),
        )

    def forward(self, x: Tensor, ids: Tensor, now: Tensor) -> Prediction:
        if (
            x.shape != (len(ids), 174)
            or now.shape != (len(ids), 3)
            or ids.ndim != 1
            or not ((ids == 0) | (ids == 1)).all()
        ):
            raise ValueError("Invalid speed group or features")
        out = x.new_empty(len(x), 208)
        for i, net in enumerate(self.experts):
            mask = ids == i
            if mask.any():
                out[mask] = net(x[mask])
        logits, dv = out.split([196, 12], 1)
        sampled = x[:, :110].view(-1, 11, 10)
        v = sampled[:, :, :3].sinh()
        delta = (v - v[:, -1:]).asinh()
        views = torch.cat([sampled[:, :, :3], delta, sampled[:, :, 7:]], 1) @ self.axes.T
        # A shared scorer sees each axis's projections, not a compass or file identifier.
        kind = torch.stack([self.axes[:, 1], self.axes[:, 1].abs(), self.axes.norm(dim=1)], 1)
        info = torch.cat([views.transpose(1, 2), kind.expand(len(x), -1, -1)], 2)
        shared = self.axis(info).transpose(1, 2)
        transition = logits.view(-1, 4, 7, 7) + shared[:, :, None]
        prob = propagate(transition.softmax(3), directions(now), self.chain)
        return Prediction(prob, transition, dv.view(-1, 4, 3), self.chain)


def chain_loss(pred: Prediction, v: Tensor) -> Tensor:
    y = directions(v.flatten(0, 1)).view(-1, 5)
    previous = y[:, :-1] if pred.chain else y[:, :1].expand(-1, 4)
    transition = pred.transition.gather(2, previous[:, :, None, None].expand(-1, 4, 1, 7)).squeeze(2)
    target = y[:, 1:].reshape(-1)
    local = F.cross_entropy(transition.flatten(0, 1), target)
    ce = F.nll_loss(pred.prob.clamp_min(1e-12).log().flatten(0, 1), target, reduction="none").view(-1, 4)
    velocity = F.smooth_l1_loss(pred.velocity, v[:, 1:] - v[:, :1], beta=0.2)
    return ((ce.sum(1) + ce[:, -1]) / 5).mean() + 0.35 * local + 0.15 * velocity


@torch.no_grad()
def observe(b: Bank, encoder: Dynamics) -> tuple[Tensor, Tensor]:
    h = b.series[:, :21]
    if h.shape != (len(b.flights), 21, 6) or not torch.isfinite(h).all():
        raise ValueError("Incomplete observations")
    latent = start(encoder, Bank(h, h.new_empty(0), b.flights))
    return torch.cat([features(h), latent], 1), route(h)


class Sample(NamedTuple):
    x: Tensor
    ids: Tensor
    velocity: Tensor


def sample(b: Bank, encoder: Dynamics) -> Sample:
    return Sample(*observe(b, encoder), b.series[:, 20::5, :3])


def fit(train: list[Sample], dev: list[Sample], label: str) -> Chain:
    if label not in ARMS or len(train) != 5:
        raise ValueError("Invalid arm")
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = Chain(label != "direct")
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32 * 48)
    sizes = (48, 48, 64, 64, 32) if label == "expanded" else (64, 64, 64, 64, 0)
    report(
        epoch=0,
        arm=label,
        train=sum(len(g.x) for g, m in zip(train, sizes, strict=True) if m),
        seed=SEED,
        validation=sum(len(g.x) for g in dev),
    )
    for epoch in range(1, 33):
        net.train()
        for _ in range(48):
            samples = [
                torch.randint(len(g.x), (m,), generator=rng) for g, m in zip(train, sizes, strict=True)
            ]
            x, ids, v = [
                torch.cat([g[k][i] for g, i in zip(train, samples, strict=True)]) for k in range(3)
            ]
            opt.zero_grad(set_to_none=True)
            loss = chain_loss(net(x, ids, v[:, 0]), v)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
        net.eval()
        with torch.no_grad():
            rows = [
                summary(
                    directions(v[:, -1]), directions(v[:, 0]), net(x, ids, v[:, 0]).prob[:, -1].argmax(1)
                )
                for x, ids, v in dev
            ]
            report(
                epoch=epoch,
                epochs=32,
                arm=label,
                one_second=sum(r["accuracy"] for r in rows) / len(dev),
                macro=sum(r["macroRecall"] for r in rows) / len(dev),
            )
    return net
