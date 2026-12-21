"""Test conditional flight rankings on development data only."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import Tensor

from .compass_errors import breakdown, delayed
from .compass_flight import Compass, compass_inputs
from .compass_trial import SPEC as REFERENCE, heads
from .context_climb import compare_streams
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics, data
from .envelope_trial import aligned
from .flight_alternatives import Alternatives, alternative_cost, evidence
from .flight_update import past_outcomes
from .force_trial import initialize
from .impulse_trial import forecast_gate
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = REFERENCE.with_name("flight-alternatives.json")


@torch.no_grad()
def training(bank: Bank, encoder: Dynamics, head: Compass) -> tuple[Tensor, ...]:
    h = bank.series[:, :21]
    x, expert = compass_inputs(h, encoder)
    base = head(x, expert)[0]
    y = directions(bank.series[:, 25::5, :3].flatten(0, 1)).view(-1, 4)
    return evidence(x, base), base, directions(h[:, -1, :3]), y


def fit(out: Path, banks: list[Bank], encoder: Dynamics, head: Compass) -> Alternatives:
    train = [training(b, encoder, head) for b in banks]
    torch.manual_seed(7148)
    gen = torch.Generator().manual_seed(7148)
    model = Alternatives().eval().requires_grad_(False)
    model.load_state_dict({**model.state_dict(), **head.state_dict()})
    rank = model.rank.train().requires_grad_(True)
    initial = fingerprint(rank)
    opt = torch.optim.AdamW(rank.parameters(), lr=0.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    draws = sha256()
    for epoch in range(1, 21):
        total = 0.0
        correct = 0
        n = 0
        for _ in range(40):
            clips = [torch.randint(len(v[0]), (128,), generator=gen) for v in train]
            for c in clips:
                draws.update(c.numpy().tobytes())
            x, base, now, y = [
                torch.cat([a[c] for a, c in zip(column, clips, strict=True)])
                for column in zip(*train, strict=True)
            ]
            scores = base + rank(x).transpose(1, 2)
            loss = alternative_cost(scores, now, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rank.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
            total += float(loss.detach())
            alt = scores.detach()[:, -1].scatter(1, now[:, None], -torch.inf).argmax(1)
            correct += int((alt == y[:, -1]).sum())
            n += int((now != y[:, -1]).sum())
        progress(
            out,
            stage="Training",
            epoch=epoch,
            step=epoch * 40,
            loss=total / 40,
            n=n,
            correct=correct,
            rank=fingerprint(rank),
        )
    if fingerprint(rank) == initial:
        raise ValueError("Unchanged ranker")
    file = out / "rank.pt"
    torch.save(rank.state_dict(), file)
    model.eval().requires_grad_(False)
    save(
        out,
        "lock",
        dict(
            policy=digest(SPEC),
            initial=initial,
            rank=fingerprint(rank),
            sha=digest(file),
            params=sum(p.numel() for p in rank.parameters()),
            encoder=fingerprint(encoder),
            head=fingerprint(head),
            candidate=fingerprint(model),
            draws=draws.hexdigest(),
        ),
    )
    return model


@torch.inference_mode()
def evaluate(
    out: Path,
    name: str,
    bank: Bank,
    encoder: Dynamics,
    arms: dict[str, Compass],
    reference: list[dict],
) -> dict:
    check_history(bank)
    progress(out, stage="Replaying", split=name)
    folder = out / name
    for key in arms:
        (folder / key).mkdir(parents=True)
    h = bank.series[:, :21]
    x, expert = compass_inputs(h, encoder)
    state = compare_streams(
        folder,
        {k: (encoder, v) for k, v in arms.items()},
        {name: bank._replace(command=torch.empty(0))},
        name == "development",
        extra={name: x[:, 174:]},
    )
    scores = state["scores"][name]
    analysis: dict = {}
    climbs: dict = {}
    observed = directions(h[:, -1, :3])[:, None, None].expand(-1, 4, 1)
    stay = {}
    for key, model in arms.items():
        rows = aligned(folder / key / (name + "-attention.jsonl"), scores[key]["trace"], reference)
        if key == "base" and rows != reference:
            raise ValueError("Changed control forecasts")
        climbs[key] = climb_breakdown(rows)
        base, q, k = model(x, expert)
        stay[key] = base.softmax(-1).gather(2, observed)
        forecasts = dict(
            fixed=base[:, -1], adaptive=delayed(base, q, k, past_outcomes(h), bank.flights)
        )
        path = directions(bank.series[:, 20:, :3].flatten(0, 1)).view(-1, 21)
        analysis[key] = {}
        for mode, v in forecasts.items():
            if [r[mode] for r in rows] != v.argmax(1).tolist():
                raise ValueError("Changed prediction in diagnostic")
            analysis[key][mode] = breakdown(v, path)
    delta = float((stay["rank"] - stay["base"]).abs().max())
    if not delta <= 1e-6:
        raise ValueError("Changed the fixed probability of continuing")
    ok = forecast_gate(
        name, scores["rank"], scores["base"], scores["base"], climbs["rank"], len(set(bank.flights))
    )
    rank_improved = all(
        analysis["rank"][m]["wrongAlternative"] < analysis["base"][m]["wrongAlternative"]
        and scores["rank"][m]["changed"]["correct"] >= scores["base"][m]["changed"]["correct"]
        for m in ("fixed", "adaptive")
    )
    return dict(
        state=state, breakdown=analysis, climbs=climbs, delta=delta, passed=ok and rank_improved
    )


def study(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking training sources")
    prior = root / "compass32-01"
    cfg = json.loads(SPEC.read_bytes())
    if (
        digest(prior / "lock.json") != cfg["reference"]
        or digest(prior / "results.json") != cfg["traces"]
    ):
        raise ValueError("Unexpected comparison")
    lock = json.loads((prior / "lock.json").read_bytes())
    previous = json.loads((prior / "results.json").read_bytes())
    _, encoder = initialize(root)
    if fingerprint(encoder) != lock["encoder"] or digest(REFERENCE) != lock["policy"]:
        raise ValueError("Changed encoder or training policy")
    head = heads(root, prior, lock)["trained"]
    banks, dev, _ = data(root)
    model = fit(out, banks, encoder, head)
    arms: dict[str, Compass] = {"base": head, "rank": model}
    meta = json.loads((out / "lock.json").read_bytes())
    results = {}
    for name, b in zip(("development", "px4dev"), dev, strict=True):
        control = aligned(
            prior / "trained" / (name + "-attention.jsonl"),
            previous["progress"]["scores"][name]["trained"]["trace"],
        )
        results[name] = evaluate(out, name, b, encoder, arms, control)
        save(out / name, "results", results[name])
    if (
        meta["encoder"] != fingerprint(encoder)
        or meta["candidate"] != fingerprint(model)
        or meta["head"] != fingerprint(head)
        or meta["policy"] != digest(SPEC)
        or meta["sha"] != digest(out / "rank.pt")
    ):
        raise ValueError("Changed study")
    save(out, "results", dict(lock=meta, development=results, deployed=False))
    progress(out, stage="Complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
