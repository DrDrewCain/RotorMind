"""Compare supplemental training on real indoor flights with matched controls."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch import Tensor
from . import entry_trial as base
from .context_trial import progress
from .chain_data import sources as nano_sources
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


NANO_SPEC = SPEC.with_name("flight-nano.json")
NANO_NAMES = ("original", "full", "quarter")


def quarter(old: Tensor, new: Tensor) -> Tensor:
    if old.ndim != 1 or old.shape != new.shape or not len(old) or len(old) % 4:
        raise ValueError("Expected equal pools divisible by four")
    ids = torch.randperm(len(old), generator=torch.Generator().manual_seed(base.SEED + 1))
    return torch.where(ids < len(old) // 4, new, old)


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
    out: Path,
    training: list[Bank],
    indoor: Bank,
    encoder: Dynamics,
    parent: Lift,
    reference: dict,
    *,
    nano: bool = False,
) -> dict:
    names = NANO_NAMES if nano else NAMES
    policy = NANO_SPEC if nano else SPEC
    groups = []
    for k, b, hop in zip(
        (*SOURCES, "airborne", "position", "Nano" if nano else "Delft"),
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
    if nano:
        all_rows = Examples(*(torch.cat([a, b]) for a, b in zip(pool, new, strict=True)))
        added = torch.arange(n) + len(pool.inputs)
        arms = ((all_rows, indices), (all_rows, added), (all_rows, quarter(indices, added)))
    else:
        arms = ((pool, indices), (new, torch.arange(n)), (new, stratify(indoor.series)))
    models = {}
    (out / "phase").mkdir()
    for name, (source, idx) in zip(names, arms, strict=True):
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
        policy=digest(policy),
        models=models,
        windows=reference["windows"] + [n],
        receipts={**reference["receipts"], "indoor": digest(out / "indoor.json")},
        parent=fingerprint(parent),
        encoder=fingerprint(encoder),
    )
    save(out, "lock", lock)
    return lock


def study(root: Path, out: Path, *, nano: bool = False) -> None:
    spec = NANO_SPEC if nano else SPEC
    names = NANO_NAMES if nano else NAMES
    prior = root / "entry44-01"
    original = digest(spec)
    cfg = json.loads(spec.read_bytes())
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
    if nano and (
        digest(SPEC) != cfg["delft"]
        or digest(SPEC.with_name("direction-chain.json")) != cfg["chain"]
    ):
        raise ValueError("Changed source protocol")
    delft_cfg = json.loads(SPEC.read_bytes())
    indoor, ledger = dataset(root / "external/flight45", delft_cfg["selection"], learn + known)
    if ledger["source"] != delft_cfg["source"]:
        raise ValueError("Unknown source")
    if nano:
        indoor, _, _, receipt = nano_sources(root / "external", learn + known + [indoor])
        if len(indoor.flights) != 10640 or len(set(indoor.flights)) != 12:
            raise ValueError("Unexpected nano training windows")
        ledger = dict(source=cfg["source"], receipt=receipt, clock50ms=summarize(indoor.series))
    else:
        ledger["stratified"] = summarize(indoor.series[stratify(indoor.series)])
    save(out, "indoor", ledger)
    lock = fit(out, learn, indoor, encoder, parent, reference, nano=nano)
    models = base.load_readers(out, parent, phase, lock, names=names, spec=spec)
    result = replay(
        root,
        out,
        {"development": dev},
        encoder,
        models,
        previous,
        names=names,
        supplement=supplement,
        include_history=True,
    )
    scores = result["progress"]["scores"]["development"]
    if (
        original != digest(spec)
        or lock["encoder"] != fingerprint(encoder)
        or any(fingerprint(models[k]) != lock["models"][k]["hash"] for k in names)
    ):
        raise ValueError("Changed policy or model")
    for folder, arm in ((prior, "presence"), (root / "brake43-01", "brake")):
        old_scores = json.loads((folder / "results.json").read_bytes())["progress"]["scores"][
            "development"
        ]
        if scores["phase"]["trace"] != old_scores["phase"]["trace"]:
            raise ValueError("Changed benchmark")
        result["checks"]["development"] &= all(
            scores[names[-1]][m]["correct"] >= old_scores[arm][m]["correct"]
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
    parser.add_argument(
        "--nano", action="store_true", help="Compare two proportions of nano-drone training data"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out, nano=args.nano)
