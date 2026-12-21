"""Matched training and delayed-feedback replay on measured trajectories only."""

from __future__ import annotations
import argparse
import math
import json
from pathlib import Path
import time
from typing import NamedTuple
from collections.abc import Callable

import torch
from torch import Tensor
import torch.nn.functional as F

from src.world.jepa import frozen_copy, ema_update
from .flight_dynamics import inputs, loss as dynamics_loss
from .direction_chain import observe
from .dynamics_trial import Bank, Dynamics
from .flight_context import Context, update, windows
from .flight_recall import report
from .flight_update import past_outcomes
from .instrument_motion import EPOCHS, STEPS
from .motion_experts import SEED
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import load_inputs, PLAN, LATENT
from .transition_trial import splits
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = PLAN.with_name("flight-context.json")
ARMS = ("average", "attention")


class Group(NamedTuple):
    x: Tensor
    route: Tensor
    past: Tensor
    target: Tensor
    clips: Tensor
    episodes: Tensor | None = None


def examples(b: Bank, net: Dynamics, stride: int) -> Group:
    idx = windows(b.series, b.flights, stride)
    target = directions(b.series[:, 25::5, :3].flatten(0, 1)).view(-1, 4)
    return Group(*observe(b, net), past_outcomes(b.series), target, idx)


def cost(logits: Tensor, target: Tensor, *, climb_weight: float = 1.0) -> Tensor:
    if climb_weight <= 0 or not math.isfinite(climb_weight):
        raise ValueError("Invalid training weight")
    ce = F.cross_entropy(logits.reshape(-1, 7), target.flatten(), reduction="none").view(-1, 4)
    if climb_weight == 1.0:
        return (ce.sum(1) + ce[:, -1]).mean() / 5
    weights = 1 + (target.reshape(-1, 4) == 3).to(ce.dtype) * (climb_weight - 1)
    weights[:, -1] *= 2
    return (ce * weights).sum() / weights.sum()


def progress(out: Path, **data: object) -> None:
    save(out, "progress", dict(at=time.time(), **data))
    report(**data)


def refresh_latent(joint: Dynamics, x: Tensor, history: Tensor) -> Tensor:
    """Replace only the 64 JEPA features, keeping any causal sensor channels."""
    if x.ndim != 3 or x.shape[2] < 174 or history.shape != (x.shape[0] * x.shape[1], 21, 6):
        raise ValueError("Expected one second of history per decision")
    latent = joint.encoder(inputs(history)).unflatten(0, x.shape[:2])
    return torch.cat([x[:, :, :110], latent, x[:, :, 174:]], 2)


def fit(
    groups: list[Group],
    arm: str,
    out: Path,
    *,
    parent: Context | None = None,
    climb_weight: float = 1.0,
    joint: Dynamics | None = None,
    series: list[Tensor] | None = None,
    frozen_encoder: str | None = None,
    exposure: Tensor | None = None,
    regularizer: Callable[[Context], Tensor] | None = None,
    seed: int | None = None,
    initialize: Callable[[], Context] = Context,
    supervise: (
        Callable[[Context, Tensor, Tensor, list[Tensor]], tuple[Tensor, Tensor, Tensor, Tensor]]
        | None
    ) = None,
) -> Context:
    if arm not in ARMS:
        raise ValueError("Unknown memory type")
    if seed is None:
        seed = SEED + int(parent is not None)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = initialize()
    if parent is not None:
        model.load_state_dict(parent.state_dict())
    if (joint is None) != (series is None):
        raise ValueError("Joint optimization requires aligned motion windows")
    teacher = None
    opt = torch.optim.AdamW(model.parameters(), lr=0.002 if parent is None else 0.001)
    if joint is not None and series is not None:
        if any(s.shape != (len(g.x), 41, 6) for s, g in zip(series, groups, strict=True)):
            raise ValueError("Inconsistent motion inputs")
        teacher = frozen_copy(joint.encoder)
        opt.add_param_group({"params": joint.parameters(), "lr": 0.0002})
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    for e in range(EPOCHS):
        total = 0.0
        correct = [0, 0]
        n = 0
        for _ in range(STEPS):
            clips = [g.clips[torch.randint(len(g.clips), (5,), generator=gen)] for g in groups]
            if exposure is not None:
                if exposure.shape != (len(groups[-1].x),):
                    raise ValueError("Exposure counter must match the final source")
                exposure.add_(torch.bincount(clips[-1].flatten(), minlength=len(exposure)))
            x, r, past, y = [
                torch.cat([value[idx] for value, idx in zip(values, clips, strict=True)])
                for values in zip(*[(g.x, g.route, g.past, g.target) for g in groups], strict=True)
            ]
            auxiliary = x.new_zeros(())
            if joint is not None and series is not None and teacher is not None:
                raw = torch.cat([s[idx] for s, idx in zip(series, clips, strict=True)]).flatten(
                    0, 1
                )
                x = refresh_latent(joint, x, raw[:, :21])
                auxiliary = dynamics_loss(joint, teacher, raw, x.new_zeros(len(raw), 4, 25))
            if supervise is None:
                outputs = model(x.flatten(0, 1), r.flatten())
            else:
                a, b, c, term = supervise(model, x.flatten(0, 1), r.flatten(), clips)
                outputs = a, b, c
                auxiliary = auxiliary + term
            base, q, k = [m.unflatten(0, r.shape) for m in outputs]
            episodes = None
            if any(g.episodes is not None for g in groups):
                episodes = torch.cat(
                    [
                        g.episodes[idx] if g.episodes is not None else torch.zeros_like(idx)
                        for g, idx in zip(groups, clips, strict=True)
                    ]
                )
            adapted = update(base, q, k, past, arm == "attention", episodes=episodes)
            obj = (
                cost(base, y, climb_weight=climb_weight)
                + cost(adapted, y, climb_weight=climb_weight)
            ) / 2 + 0.5 * auxiliary
            if regularizer is not None:
                obj = obj + regularizer(model)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if joint is not None:
                torch.nn.utils.clip_grad_norm_(joint.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if joint is not None and teacher is not None:
                ema_update(teacher, joint.encoder, 0.995)
            decay.step()
            total += obj.item()
            for j, m in enumerate((base, adapted)):
                correct[j] += int((m.detach()[:, :, -1].argmax(-1) == y[:, :, -1]).sum())
            n += r.numel()
        progress(
            out,
            stage="Training",
            arm=arm,
            epoch=e + 1,
            epochs=EPOCHS,
            initial_lr=decay.base_lrs[0],
            loss=total / STEPS,
            n=n,
            correct=correct,
            step=(e + 1) * STEPS,
            hash=fingerprint(model),
            encoder=fingerprint(joint.encoder) if joint is not None else frozen_encoder,
        )
    torch.save(model.state_dict(), out / (arm + ".pt"))
    return model.eval().requires_grad_(False)


def train(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking flight clocks")
    net, known = load_inputs(root)
    training, _, _ = splits(root, known)
    groups = [examples(b, net, stride) for b, stride in zip(training, [20, 1, 20, 20])]
    info = dict(
        policy=digest(SPEC),
        encoder=LATENT,
        windows=[len(g.x) for g in groups],
        clips=[len(g.clips) for g in groups],
    )
    save(out, "inputs", info)
    locks = {}
    for arm in ARMS:
        model = fit(groups, arm, out)
        locks[arm] = dict(
            hash=fingerprint(model),
            file=digest(out / (arm + ".pt")),
            parameters=sum(p.numel() for p in model.parameters()),
        )
    save(out, "lock", dict(**info, models=locks))
    progress(out, stage="Weights locked", models=locks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.root, args.out)
