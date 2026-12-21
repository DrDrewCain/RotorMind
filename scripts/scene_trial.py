"""Compare current and remembered stereo surfaces on the locked flight clock."""

from __future__ import annotations

import argparse
from itertools import groupby
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch import Tensor

from .body_attitude import compare, pooled_forecast

from .inertial_stream import Stream, Windows, collect
from .instrument_motion import Signals, encode, fit
from .recorded_eval import TRAIN, EUROC
from .recorded_words import digest
from .scene_memory import FEATURES, HZ, IMAGES, manifest
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/scene-memory.json"
TENSORS = "b45fbdcfaf2be6486d0c68052041dc47316ca7fe702d61569a232b5a0c886e40"
ARMS = ("control", "recent", "memory")


def channels(visual: Tensor, arm: str) -> Tensor:
    if (
        arm not in ARMS
        or visual.shape != (len(visual), 2, 7, FEATURES)
        or not visual.isfinite().all()
    ):
        raise ValueError("Incomplete spatial observations or unknown model")
    absent = torch.zeros_like(visual[:, 0])
    return torch.cat(
        [visual[:, 0] if arm != "control" else absent, visual[:, 1] if arm == "memory" else absent],
        2,
    )


def aligned(group: Stream, root: Path, bank: Path, meta: dict) -> tuple[Stream, Tensor]:
    at = 0
    rows = []
    ids = []
    images = []
    for name, entries in groupby(group.flights):
        n = len(list(entries))
        audit = meta["records"][name]
        path = bank / (name + ".pt")
        if (
            digest(path) != audit["sha"]
            or digest(root / "external/vision-eth" / name / "meta.json") != audit["source"]
        ):
            raise ValueError("Changed map inputs")
        obs = torch.load(path, weights_only=True, map_location="cpu")
        if obs["audit"] != {k: v for k, v in audit.items() if k != "sha"}:
            raise ValueError("Mismatched image manifest")
        every = 5 if name in TRAIN else 1
        idx = torch.arange(0, n, every)
        expected = HZ + idx * (10 if name in TRAIN else HZ)
        if not torch.equal(obs["ticks"], expected) or len(idx) != len(obs["features"]):
            raise ValueError("Misaligned camera and predictor")
        ids.extend([name] * len(idx))
        rows.append(at + idx)
        images.append(obs["features"])
        at += n
    take = torch.cat(rows)
    return Stream(Windows(*(x[take] for x in group.data)), ids), torch.cat(images)


def attach(x: Signals, images: Tensor, arm: str) -> Signals:
    return x._replace(motion=torch.cat([x.motion, channels(images, arm)], dim=2))


def run(root: Path, bank: Path, pool: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = json.loads(SPEC.read_bytes())
    meta = json.loads((bank / "catalog.json").read_bytes())
    if (
        policy["reference"] != digest(pool / "results.json")
        or policy["image_index"] != IMAGES
        or any(meta[k] != v for k, v in manifest(root).items())
    ):
        raise ValueError("Changed split or registered input")
    # Check exact extracted values separately from version-dependent torch archives.
    h = sha256()
    for name in sorted(meta["records"]):
        if name not in EUROC:
            raise ValueError("Unexpected feature source")
        d = torch.load(bank / (name + ".pt"), weights_only=True, map_location="cpu")
        h.update(name.encode())
        for k in ("ticks", "features"):
            h.update(d[k].contiguous().numpy().tobytes())
    if h.hexdigest() != TENSORS:
        raise ValueError("Changed map tensors")
    reference = json.loads((pool / "results.json").read_bytes())["results"]["euroc"]
    net, _ = load_inputs(root)
    groups, audit = collect(root)
    save(out, "audit", audit)
    sets = {k: aligned(groups[k], root, bank, meta) for k in ("train", "dev", "euroc")}
    extra = groups["extra"]
    sets["extra"] = extra, torch.zeros(len(extra.flights), 2, 7, FEATURES)
    base = {k: encode(g.data, net) for k, (g, _) in sets.items() if k != "euroc"}
    models = {}
    locks = {}
    for arm in ARMS:

        def sample(k: str) -> tuple[Signals, Windows]:
            g, images = sets[k]
            return attach(base[k], images, arm), g.data

        model = fit("rotor", [sample("train"), sample("extra")], sample("dev"), label=arm)
        path = out / (arm + ".pt")
        torch.save(model.state_dict(), path)
        locks[arm] = dict(hash=fingerprint(model), sha=digest(path))
        models[arm] = model
    save(out, "checkpoints", locks)
    g, images = sets["euroc"]
    if len(g.flights) != 448:
        raise ValueError("Expected the unchanged EuRoC test")
    predictions = {}
    for arm, model in models.items():

        def predict(w: Windows) -> tuple[Tensor, Tensor, Tensor]:
            return pooled_forecast(Stream(w, g.flights), attach(encode(w, net), images, arm), model)

        scores = predict(g.data)
        repeated = predict(Windows(g.data.series[:, :21], g.data.sensor, torch.empty(0)))
        if (
            any(not torch.equal(a, b) for a, b in zip(scores, repeated, strict=True))
            or fingerprint(model) != locks[arm]["hash"]
        ):
            raise ValueError("Future access or changed checkpoint")
        predictions[arm] = scores
    result = compare(g, predictions, "euroc", out, pool, reference, "memory")
    if fingerprint(net) != LATENT:
        raise ValueError("Changed encoder")
    save(
        out,
        "results",
        dict(
            results={"euroc": result},
            checkpoints=locks,
            encoder=LATENT,
            policy=digest(SPEC),
            audit=digest(out / "audit.json"),
            maps=digest(bank / "catalog.json"),
            coverage=(images.abs().sum((2, 3)) > 0).sum(0).tolist(),
            retrospective=True,
            passed=result["passed"],
            deployed=False,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bank", "pool", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    run(args.root, args.bank, args.pool, args.out)
