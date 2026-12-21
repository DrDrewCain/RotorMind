"""Compare motion, causal inertial measurements and train-only rotor supervision."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .diagnose_recorded import summary
from .dynamics_trial import Bank, Dynamics, start
from .flight_recall import report
from .inertial_stream import Windows
from .motion_experts import SEED, route
from .train_flight import directions

ARM = ("motion", "instruments", "rotor")
AXES = torch.tensor(
    [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
    dtype=torch.float32,
)
EPOCHS = 26
STEPS = 40


class Signals(NamedTuple):
    motion: Tensor
    imu: Tensor
    latent: Tensor
    ids: Tensor
    now: Tensor


def projections(h: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """Ten 100 ms frames for each candidate, integrating the two 50 ms measurements."""

    def project(v: Tensor) -> Tensor:
        return v @ AXES.T

    def repeat(v: Tensor) -> Tensor:
        speed: Tensor = v.norm(dim=2, keepdim=True)
        return speed.expand(-1, -1, 7)

    v = h[:, ::2, :3]
    up = h[:, 2::2, 3:]
    motion = torch.cat(
        [
            project(v[:, 1:]),
            project(v.diff(dim=1) * 5),
            project(v[:, 1:] - v[:, -1:]),
            project((up - AXES[3]) * 9.81),
            repeat(v[:, 1:]),
        ],
        1,
    )
    gyro, force, wobble, noise = s.reshape(len(s), 10, 2, 12).mean(2).split(3, 2)
    rate = torch.linalg.cross(gyro, up)
    obs = torch.cat(
        [
            project(force),
            project(rate),
            repeat(gyro),
            repeat(wobble),
            repeat(noise),
            project(noise).abs(),
        ],
        1,
    )
    return motion.transpose(1, 2).asinh(), obs.transpose(1, 2).asinh()


@torch.no_grad()
def encode(w: Windows, net: Dynamics) -> Signals:
    h = w.series[:, :21]
    if (
        h.shape != (len(h), 21, 6)
        or w.sensor.shape != (len(h), 20, 12)
        or not h.isfinite().all()
        or not w.sensor.isfinite().all()
    ):
        raise ValueError("Missing observations")
    z = start(net, Bank(h, h.new_empty(0), []))
    parts = [projections(x, y) for x, y in zip(h.split(512), w.sensor.split(512), strict=True)]
    motion, sensor = [torch.cat(v) for v in zip(*parts, strict=True)]
    return Signals(motion, sensor, z, route(h), h[:, -1, :3])


class Prediction(NamedTuple):
    logits: Tensor
    velocity: Tensor
    motor: Tensor


class Forecast(nn.Module):
    def __init__(self, arm: str, motion_width: int = 50) -> None:
        super().__init__()
        if arm not in ARM:
            raise ValueError("Unknown arm")
        self.measured = arm != "motion"
        self.shared = nn.Sequential(
            nn.Linear(motion_width + 60 + 4, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.state = nn.Sequential(nn.Linear(112, 48), nn.SiLU())
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 4)) for _ in range(2)
        )
        self.dv = nn.Linear(48, 12)
        self.effort = nn.Linear(48, 5)

    def represent(self, x: Signals) -> tuple[Tensor, Tensor]:
        if x.ids.shape != (len(x.now),) or not ((x.ids == 0) | (x.ids == 1)).all():
            raise ValueError("Bad routing assignment")
        sensor = x.imu if self.measured else torch.zeros_like(x.imu)
        axes = AXES[:, 1]
        types = torch.stack([axes, axes.abs(), AXES.norm(dim=1)], 1).expand(len(x.now), -1, -1)
        current = F.one_hot(directions(x.now), 7)[:, :, None].float()
        local = self.shared(torch.cat([x.motion, sensor, types, current], 2))
        z = self.state(torch.cat([local.amax(1), x.latent], 1))
        joint = torch.cat([local, z[:, None].expand(-1, 7, -1)], 2)
        return joint, z

    def heads(self, x: Signals, joint: Tensor, z: Tensor) -> Prediction:
        out = joint.new_empty(len(x.now), 7, 4)
        for j, expert in enumerate(self.experts):
            mask = x.ids == j
            if mask.any():
                out[mask] = expert(joint[mask])
        return Prediction(out.transpose(1, 2), self.dv(z).view(-1, 4, 3), self.effort(z))

    def forward(self, x: Signals) -> Prediction:
        return self.heads(x, *self.represent(x))

    def training_loss(
        self,
        x: Signals,
        v: Tensor,
        rpm: Tensor,
        motor: bool,
        train_shift: Tensor | None,
        *,
        target: Tensor | None = None,
    ) -> Tensor:
        return loss(self(x), v, rpm, motor, train_shift)


def loss(
    p: Prediction, v: Tensor, rpm: Tensor, motor: bool, train_shift: Tensor | None = None
) -> Tensor:
    target = directions(v[:, 1:].flatten(0, 1))
    logits = p.logits
    if train_shift is not None:
        if train_shift.shape != (4, 7) or not train_shift.isfinite().all():
            raise ValueError("Invalid per-horizon training offset")
        logits = logits + train_shift
    ce = F.cross_entropy(logits.flatten(0, 1), target, reduction="none").view(-1, 4)
    result = (ce.mean() + ce[:, -1].mean()) * 0.5 + 0.2 * F.smooth_l1_loss(
        p.velocity, v[:, 1:] - v[:, :1], beta=0.2
    )
    if motor:
        mask = rpm[:, :, 1] > 0.5
        if mask.any():
            result = result + 0.25 * F.smooth_l1_loss(p.motor[mask], rpm[:, :, 0][mask], beta=0.1)
    return result


def fit(
    arm: str,
    groups: list[tuple[Signals, Windows]],
    dev: tuple[Signals, Windows],
    *,
    label: str | None = None,
    build: Callable[[str, int], Forecast] = Forecast,
    train_shift: Tensor | None = None,
    targets: list[Tensor] | None = None,
    sample: Callable[[torch.Generator], list[Tensor]] | None = None,
) -> Forecast:
    if sample is None and len(groups) != 2:
        raise ValueError("Both training sources required")
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = build(arm, groups[0][0].motion.size(-1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS)
    report(
        arm=label or arm,
        epoch=0,
        train=sum(len(x.now) for x, _ in groups),
        validation=len(dev[0].now),
        seed=SEED,
    )
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for _ in range(STEPS):
            idx = (
                sample(g)
                if sample is not None
                else [torch.randint(len(x.now), (80,), generator=g) for x, _ in groups]
            )
            b = Signals(
                *(
                    torch.cat([x[k][i] for i, (x, _) in zip(idx, groups, strict=True)])
                    for k in range(len(Signals._fields))
                )
            )
            v = torch.cat([w.series[i, 20::5, :3] for i, (_, w) in zip(idx, groups, strict=True)])
            motor = torch.cat([w.rpm[i] for i, (_, w) in zip(idx, groups, strict=True)])
            opt.zero_grad(set_to_none=True)
            target = (
                None
                if targets is None
                else torch.cat([t[i] for i, t in zip(idx, targets, strict=True)])
            )
            model.training_loss(b, v, motor, arm == "rotor", train_shift, target=target).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            inputs, window = dev
            pred = model(inputs).logits[:, -1].argmax(1)
            m = summary(directions(window.series[:, -1, :3]), directions(inputs.now), pred)
            report(
                arm=label or arm,
                epoch=epoch,
                epochs=EPOCHS,
                one_second=m["accuracy"],
                macro=m["macroRecall"],
            )
    return model
