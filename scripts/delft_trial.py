"""Compare supplemental training on real indoor obstacle avoidance flights."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch import Tensor
from . import entry_trial as base
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .flight_delft import dataset, summarize
from .flight_entry import Entry
from .flight_lift import Lift, supplement
from .motion_experts import SOURCES
from .recorded_words import digest
from .revision_trial import Examples, optimize, replay
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = base.SPEC.with_name("flight-delft.json")
NAMES = ("original", "indoor", "balanced")


def stratify(x: Tensor) -> Tensor:
    path = directions(x[:, 20:, :3].flatten(0, 1)).reshape(-1, 21)
    late = (path[:, :11] != path[:, -1:]).all(1)
    steady = path[:, 0] == path[:, -1]
    rng = torch.Generator().manual_seed(base.SEED)
    picks = []
    n = len(x)
    for mask, count in zip(
        (late, ~(steady | late), steady), (n // 2, n // 4, n - n // 2 - n // 4), strict=True
    ):
        indices = mask.nonzero().flatten()
        if not len(indices):
            raise ValueError("Empty flight stratum")
        order = torch.randperm(len(indices), generator=rng)
        picks.append(indices[order[torch.arange(count) % len(indices)]])
    return torch.cat(picks)[torch.randperm(n, generator=rng)]


def fit(
    out: Path, training: list[Bank], indoor: Bank, encoder: Dynamics, parent: Lift, reference: dict
) -> dict:
    groups = []
    for k, b, hop in zip(
        (*SOURCES, "airborne", "position", "Delft"),
        [*training, indoor],
        (1, 20, 1, 1, 20, 20, 1),
        strict=True,
    ):
        progress(out, stage="Encoding", source=k, n=len(b.flights))
        groups.append(base.prepare(b, hop, encoder, parent))
    new = groups.pop()
    n = len(new.inputs)
    pool = Examples(*(torch.cat(v) for v in zip(*groups, strict=True)))
    if n > len(pool.inputs):
        raise ValueError("Insufficient control examples")
    indices = torch.randperm(len(pool.inputs), generator=torch.Generator().manual_seed(base.SEED))[
        :n
    ]
    arms = ((pool, indices), (new, torch.arange(n)), (new, stratify(indoor.series)))
    models = {}
    (out / "phase").mkdir()
    for name, (source, idx) in zip(NAMES, arms, strict=True):
        (out / name).mkdir()
        torch.manual_seed(base.SEED)
        model = Entry(parent)
        extra = Examples(*(v[idx] for v in source))
        item = optimize(
            out,
            name,
            model.entry,
            groups + [extra],
            base.SEED,
            "entry.pt",
            lambda _, net, b: base.cost("presence", net, b),
        )
        models[name] = dict(
            **item,
            hash=fingerprint(model),
            selection=sha256(idx.numpy().tobytes()).hexdigest(),
            uniquePool=int(idx.unique().numel()),
            changes=int((extra.logits != extra.outcome).sum()),
            starts=int(((extra.logits != 3) & (extra.outcome == 3)).sum()),
        )
    if len({(m["initial"], m["draws"], tuple(m["seen"])) for m in models.values()}) != 1:
        raise ValueError("Unmatched training")
    lock = dict(
        policy=digest(SPEC),
        models=models,
        windows=reference["windows"] + [n],
        receipts={**reference["receipts"], "indoor": digest(out / "indoor.json")},
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
    )
    save(out, "lock", lock)
    return lock


def study(root: Path, out: Path) -> None:
    prior = root / "entry44-01"
    original = digest(SPEC)
    cfg = json.loads(SPEC.read_bytes())
    if (
        digest(prior / "lock.json") != cfg["reference"]
        or digest(prior / "results.json") != cfg["prior"]
        or digest(base.SPEC) != cfg["policy"]
    ):
        raise ValueError("Changed training protocol")
    encoder, parent, phase, previous, learn, dev, known, reference = base.training_sources(
        root, out
    )
    old = json.loads((prior / "lock.json").read_bytes())
    if any(old[k] != reference[k] for k in ("windows", "encoder", "parent", "receipts")):
        raise ValueError("Changed training inputs")
    indoor, ledger = dataset(root / "external/flight45", cfg["selection"], learn + known)
    if ledger["source"] != cfg["source"]:
        raise ValueError("Unknown source")
    ledger["stratified"] = summarize(indoor.series[stratify(indoor.series)])
    save(out, "indoor", ledger)
    lock = fit(out, learn, indoor, encoder, parent, reference)
    models = base.load_readers(out, parent, phase, lock, names=NAMES, spec=SPEC)
    result = replay(
        root,
        out,
        {"development": dev},
        encoder,
        models,
        previous,
        names=NAMES,
        supplement=supplement,
        include_history=True,
    )
    scores = result["progress"]["scores"]["development"]
    if (
        original != digest(SPEC)
        or lock["encoder"] != fingerprint(encoder)
        or any(fingerprint(models[k]) != lock["models"][k]["hash"] for k in NAMES)
    ):
        raise ValueError("Changed policy or model")
    for folder, arm in ((prior, "presence"), (root / "brake43-01", "brake")):
        old_scores = json.loads((folder / "results.json").read_bytes())["progress"]["scores"][
            "development"
        ]
        if scores["phase"]["trace"] != old_scores["phase"]["trace"]:
            raise ValueError("Changed benchmark")
        result["checks"]["development"] &= all(
            scores["balanced"][m]["correct"] >= old_scores[arm][m]["correct"]
            for m in ("fixed", "adaptive")
        )
    save(
        out,
        "results",
        dict(**result, weights=lock, deployed=False, developmentOnly=True, overlap=0),
    )
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
