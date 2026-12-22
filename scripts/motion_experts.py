"""Matched slow and fast flight heads for the measured motion representation."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .dynamics_trial import Bank, Dynamics, data, start, horizons, POLICY
from .feedback_trial import paired
from .flight_recall import report
from .freestyle_replay import CHECKPOINT
from .recorded_words import digest
from .sequence_flight import context, adapt
from .diagnose_recorded import summary
from .tii_dynamics import collect
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SEED = 7141
SPEC = POLICY.with_name("motion-experts.json")
SOURCES = ("euroc", "px4", "autonomous", "piloted")


def route(h: Tensor) -> Tensor:
    active: Tensor = (h[:, -6:, :3].norm(dim=-1).mean(1) >= 2.0).long()
    return active


def features(h: Tensor) -> Tensor:
    if h.shape[1:] != (21, 6):
        raise ValueError("Only trailing measured history is allowed")
    v = h[:, ::2, :3]
    speed = v.norm(dim=2, keepdim=True)
    return torch.cat([v.asinh(), (v * speed).asinh(), speed.asinh(), h[:, ::2, 3:] * 3], 2).flatten(1)


class Experts(nn.Module):
    def __init__(self, latent: bool, *, history_width: int = 0) -> None:
        super().__init__()
        self.latent = latent
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(174 + history_width, 128),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                    nn.Dropout(0.12),
                    nn.Linear(128, 96),
                    nn.SiLU(),
                    nn.Linear(96, 43),
                )
                for _ in range(2)
            ]
        )

    def forward(self, x: Tensor, z: Tensor, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shared = torch.cat([x, z if self.latent else torch.zeros_like(z)], 1)
        result = x.new_empty(len(x), 43)
        if ids.shape != (len(x),) or ((ids != 0) & (ids != 1)).any():
            raise ValueError("Invalid expert")
        for i, head in enumerate(self.experts):
            selected = ids == i
            if selected.any():
                result[selected] = head(shared[selected])
        return result[:, :28].reshape(-1, 4, 7), result[:, 28:40].reshape(-1, 4, 3), result[:, 40:]


def prepare(bank: Bank, net: Dynamics) -> tuple[Tensor, ...]:
    h = bank.series[:, :21]
    dv = bank.series[:, 25::5, :3] - h[:, -1:, :3]
    a = (bank.series[:, 22, :3] - h[:, -1, :3]) * 10
    return features(h), start(net, bank), route(h), bank.series[:, 25::5, :3], dv, a


def fit(
    sets: list[tuple[Tensor, ...]],
    dev: list[tuple[Tensor, ...]],
    arm: str,
    *,
    history_width: int = 0,
    label: str | None = None,
) -> Experts:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = Experts(arm == "latent", history_width=history_width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24 * 48)
    report(
        epoch=0,
        seed=SEED,
        arm=label or arm,
        train=sum(len(t[0]) for t in sets),
        validation=sum(len(t[0]) for t in dev),
    )
    for step in range(1, 25):
        model.train()
        for _ in range(48):
            ids = [torch.randint(len(t[0]), (64,), generator=gen) for t in sets]
            x, z, m, y, d, a = [
                torch.cat([g[k][i] for g, i in zip(sets, ids, strict=True)]) for k in range(6)
            ]
            p, v, acc = model(x, z, m)
            cost = (
                F.cross_entropy(p.flatten(0, 1), directions(y.flatten(0, 1)))
                + 0.25 * F.smooth_l1_loss(v, d, beta=0.2)
                + 0.1 * F.smooth_l1_loss(acc, a, beta=0.5)
            )
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
        model.eval()
        with torch.no_grad():
            values = []
            for x, z, m, y, d, _ in dev:
                pred = model(x, z, m)[0][:, -1].argmax(1)
                values.append(summary(directions(y[:, -1]), directions(y[:, -1] - d[:, -1]), pred))
            report(
                epoch=step,
                epochs=24,
                arm=label or arm,
                one_second=sum(s["accuracy"] for s in values) / 2,
                macro=sum(s["macroRecall"] for s in values) / 2,
            )
    return model


@torch.no_grad()
def score(net: Experts, b: Bank, prepared: tuple[Tensor, ...]) -> tuple[dict, list[dict]]:
    x, z, m, y, _, _ = prepared
    logits, dv, _ = net(x, z, m)
    v = b.series[:, 20, :3]
    now, actual = directions(v), directions(y[:, -1])
    final = logits[:, -1]
    fixed = final.argmax(1)
    traces = []
    online = torch.zeros_like(actual)
    for name in sorted(set(b.flights)):
        idx = torch.tensor([i for i, k in enumerate(b.flights) if k == name])
        if len(idx) > 1 and not torch.equal(v[idx[1:]], y[idx[:-1], -1]):
            raise ValueError("Unconfirmed feedback")
        features = context(v[idx], final[idx], torch.zeros(len(idx), 7, 1))
        pred, n = adapt(final[idx], features, actual[idx], 1)
        if n != len(idx) - 1:
            raise ValueError("Update count drift")
        online[idx] = pred.argmax(1)
        for j, i in enumerate(idx):
            traces.append(
                dict(
                    file=name,
                    t=j,
                    actual=int(actual[i]),
                    now=int(now[i]),
                    fixed=int(fixed[i]),
                    adaptive=int(online[i]),
                    expert=int(m[i]),
                    feedback=None if not j else j - 1,
                )
            )
    return (
        dict(
            fixed=summary(actual, now, fixed),
            adaptive=summary(actual, now, online),
            velocity=horizons(b, v[:, None] + dv),
            fast=int(m.sum()),
        ),
        traces,
    )


def qualifies(m: dict) -> bool:
    c = m["changed"]
    return bool(
        m["accuracy"] >= 0.9
        and m["macroRecall"] >= 0.9
        and c["n"]
        and c["correct"] >= 0.9 * c["n"]
        and m["climbsCorrect"] >= 0.9 * m["climbs"]
    )


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    base = root / "dynamics-01"
    parent = json.loads((base / "results.json").read_bytes())
    transfer = json.loads((root / "tii-01/results.json").read_bytes())
    previous = root / "centered-run-183/motion.pt"
    if (
        digest(previous) != CHECKPOINT
        or digest(base / "dynamics.pt") != parent["sha"]
        or transfer["checkpoint"] != parent["hash"]
    ):
        raise ValueError("Unexpected training inputs")
    known = torch.load(previous, map_location="cpu", weights_only=True)["hashes"]
    net = Dynamics().eval().requires_grad_(False)
    net.load_state_dict(torch.load(base / "dynamics.pt", weights_only=True, map_location="cpu"))
    train, dev, test = data(root)
    for group in SOURCES[2:]:
        train_bank, _, b, _ = collect(root, known, group)
        train.append(train_bank)
        test.append(b)
    if any(set(t.flights) & set(b.flights) for t, b in zip(train, test, strict=True)):
        raise ValueError("Training/evaluation overlap")
    examples = [prepare(t, net) for t in train]
    validation = [prepare(t, net) for t in dev]
    models = {}
    selected = {}
    for arm in ("observed", "latent"):
        model = fit(examples, validation, arm)
        models[arm] = model
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        selected[arm] = dict(sha=digest(path), hash=fingerprint(model))
    results = {}
    for group, b in zip(SOURCES, test, strict=True):
        parts = prepare(b, net)
        rows = {}
        scores = {}
        for arm, model in models.items():
            m, r = score(model, b, parts)
            if (m, r) != score(model, b, parts):
                raise ValueError("Inconsistent forecasts")
            trace = out / f"{group}-{arm}.jsonl"
            trace.write_text("".join(json.dumps(e) + "\n" for e in r))
            rows[arm] = r
            scores[arm] = dict(**m, trace=digest(trace))
            a = m["adaptive"]
            report(dataset=group + " / " + arm, n=len(r), accuracy=a["accuracy"], changed=a["changed"])
        m = scores["latent"]
        old = (parent["stats"] if group in SOURCES[:2] else transfer["groups"])[group]["scores"]
        floor = max(
            scores["observed"]["adaptive"]["correct"],
            m["fixed"]["correct"],
            old["adaptive"][-1]["correct"],
            old["persistence"][-1]["correct"],
            249 if group == "euroc" else 0,
        )
        passed = qualifies(m["fixed"]) and qualifies(m["adaptive"]) and m["adaptive"]["correct"] >= floor
        results[group] = dict(
            scores=scores, paired=paired(rows["observed"], rows["latent"]), passed=passed
        )
    if fingerprint(net) != parent["hash"]:
        raise ValueError("Encoder changed")
    save(
        out,
        "results",
        dict(
            groups=results,
            selected=selected,
            policy=digest(SPEC),
            base=parent["hash"],
            train=[len(t.flights) for t in train],
            deployed=False,
            confirmatory=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
