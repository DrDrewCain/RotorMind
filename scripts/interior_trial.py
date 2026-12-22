"""Recheck a live panorama checkpoint without adjoining camera borders."""

from __future__ import annotations

import argparse
import json
import shutil
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn

from .live_world import initialize
from .photo_audit import count_unique, verified_training
from .photo_controls import edge_only, shift
from .photo_interior import compare, crop, fit, head, predict, resize, shadow
from .photo_screen import read
from .photo_stream import grade, load_bank, validate_lock
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint
from .world_batches import Inputs

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/photo-interior.json"


def progress(out: Path, stage: str, **values: object) -> dict:
    event = dict(stage=stage, **values)
    save(out, "progress", event)
    print(json.dumps(event, allow_nan=False), flush=True)
    return event


def count(z: Tensor) -> Tensor:
    return count_unique(z.reshape(384, 64), torch.arange(64))


@torch.no_grad()
def controls(cubes: Tensor, net: nn.Module, x: Tensor, index: int) -> list[float]:
    masked = torch.zeros_like(cubes)
    masked[:, :, 8:56, 8:56] = crop(cubes)
    if not torch.equal(compare(masked), x):
        raise ValueError("Excluded pixels affected scores")
    if index == 0 and count(predict(net, compare(cubes[:1].expand_as(cubes)))).any():
        raise ValueError("Identical controls gave unique matches")
    scores = predict(net, x)
    errors = []
    for k in range(6):
        moved, order = shift(cubes, k, index * 9 + k + 1)
        changed = compare(moved)
        torch.testing.assert_close(changed[k], x[k][:, order])
        z = predict(net, changed)[k]
        torch.testing.assert_close(z, scores[k][:, order], rtol=1e-4, atol=1e-4)
        if not torch.equal(order[z.argmax(1)], scores[k].argmax(1)):
            raise ValueError("Candidate position changed a decision")
        errors.append(float((z - scores[k][:, order]).abs().max()))
    return errors


def evaluate(
    out: Path, net: nn.Module, banks: list[Tensor], updates: list[Tensor], repeat: int
) -> dict:
    if len(banks) != 3 or len(updates) != 2:
        raise ValueError("Incomplete photo stream")
    adaptive = deepcopy(net)
    events: list[dict] = []
    scores: dict[str, list[Tensor]] = {"fixed": [], "adaptive": [], "independent": []}
    for i, x in enumerate(banks):
        with torch.no_grad():
            scores["fixed"].append(count(predict(net, x)))
            scores["independent"].append(count(net(x).squeeze(-1)))
            scores["adaptive"].append(count(predict(adaptive, x)))
        progress(
            out,
            "Scored before feedback",
            bank=i + 1,
            repeat=repeat,
            updates=len(events),
            correct={k: int(v[-1].sum()) for k, v in scores.items()},
            hash=fingerprint(adaptive),
        )
        if i < 2:
            events.append(shadow(adaptive, updates[i]))
    decisions = {k: torch.stack(v) for k, v in scores.items()}
    return dict(
        events=events,
        decisions={k: v.tolist() for k, v in decisions.items()},
        scores={k: grade(v) for k, v in decisions.items()},
    )


def warmup(cubes: Tensor) -> list[Tensor]:
    if len(cubes) != 128:
        raise ValueError("Expected both original training banks")
    return [compare(bank) for bank in cubes.split(64)]


def run(root: Path, active: Path, out: Path) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(834)
    out.mkdir(exist_ok=False)
    policy = read(POLICY)
    path = root / "field07-lock.json"
    seam = root / "seam-photos/seam.pt"
    if digest(path) != policy["manifest"] or digest(seam) != policy["training"]:
        raise ValueError("Photo protocol mismatch")
    lock = read(path)
    validate_lock(lock)
    checkpoint = out / "candidate.pt"
    shutil.copyfile(active / "candidate.pt", checkpoint)
    progress(out, "Verifying checkpoint")
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, checkpoint, None, with_prior=True)
    parent = online.model.eval().requires_grad_(False)
    with (active / "updates.jsonl").open() as f:
        record = next(
            r for r in map(json.loads, f) if "validation" in r and r["step"] == source["step"]
        )
    if (
        not src.plane
        or record["digest"] != source["digest"]
        or fingerprint(parent) != source["digest"]
    ):
        raise ValueError("Checkpoint does not match its validation")
    training = torch.load(seam, map_location="cpu", weights_only=True)["photos"]
    if len(set(training.values())) != 128 or set(training.values()) & {
        r["projected"] for r in lock["selected"]
    }:
        raise ValueError("Training photo in replay")
    save(
        out,
        "lock",
        dict(
            policy=digest(POLICY),
            source=source,
            checkpoint=digest(checkpoint),
            validation=record["validation"]["panorama"],
            manifest=digest(path),
        ),
    )
    progress(out, "Checking training photos", step=source["step"])
    train = warmup(verified_training(root / "external/photos", training))
    net = head(train[0])
    initial = fingerprint(net)
    history = []
    for event in fit(net, train, 160, 0.003):
        history.append(event)
        if event["step"] % 10 == 0:
            progress(out, "Training", **event)
    if fingerprint(net) == initial:
        raise ValueError("Training made no change")
    net.eval()
    torch.save(net.state_dict(), out / "interior.pt")
    save(
        out, "training", dict(initial=initial, history=history, weights=digest(out / "interior.pt"))
    )
    src.test_cities.append("interior")

    @torch.no_grad()
    def encode(cubes: Tensor) -> Tensor:
        src.maps["interior"] = cubes
        try:
            return src.panorama("interior", torch.Generator().manual_seed(9483), 1.0, 0.0)
        finally:
            del src.maps["interior"]

    baseline: dict[str, list[Tensor]] = {"full": [], "cropped": [], "latent": [], "contour": []}
    features = []
    errors = []
    for i in range(5):
        progress(
            out,
            "Verifying test photos" if i < 3 else "Verifying feedback photos",
            bank=i + 1,
            hash=fingerprint(net),
        )
        cubes = load_bank(root / "external/commons-field", lock["selected"][64 * i : 64 * (i + 1)])
        x = compare(cubes)
        features.append(x)
        if i < 3:
            inner = crop(cubes)
            reduced = encode(resize(inner))
            baseline["latent"].append(count(reduced[..., 0]))
            baseline["contour"].append(count(edge_only(inner)))
            baseline["full"].append(count(parent({"panorama": encode(cubes)})["panorama"]))
            baseline["cropped"].append(count(parent({"panorama": reduced})["panorama"]))
            progress(
                out,
                "Checking hidden view order",
                bank=i + 1,
                correct={k: int(v[-1].sum()) for k, v in baseline.items()},
            )
            errors.extend(controls(cubes, net, x, i))

    report = evaluate(out, net, features[:3], features[3:], 1)
    if report != evaluate(out, net, features[:3], features[3:], 2):
        raise ValueError("Replay changed")
    if fingerprint(net) != history[-1]["hash"] or fingerprint(parent) != source["digest"]:
        raise ValueError("Fixed model changed")
    for k, v in baseline.items():
        decisions = torch.stack(v)
        report["scores"][k] = grade(decisions)
        report["decisions"][k] = decisions.tolist()
    fixed = report["scores"]["fixed"]
    adaptive = report["scores"]["adaptive"]
    passed = fixed["passed"] and adaptive["passed"] and adaptive["correct"] >= fixed["correct"]
    summary = progress(
        out,
        "Complete",
        passed=passed,
        scores=report["scores"],
        hash=history[-1]["hash"],
        step=source["step"],
    )
    save(
        out,
        "results",
        dict(
            **report,
            passed=passed,
            progress=summary,
            lock=digest(out / "lock.json"),
            training=digest(out / "training.json"),
            permutations=errors,
            identical=0,
            replays=2,
            parameters=sum(p.numel() for p in net.parameters()),
            retrospective=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "active", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.active, args.out)
