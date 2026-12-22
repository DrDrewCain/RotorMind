"""Test exact one-to-one retrieval on the locked, border-excluded replay."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor
from scipy.optimize import linear_sum_assignment

from .interior_trial import count, progress, warmup
from .live_world import initialize
from .photo_audit import verified_training
from .photo_interior import compare, crop, fit, head, predict, resize, shadow
from .photo_screen import read
from .photo_stream import grade, load_bank, validate_lock
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import fingerprint
from .world_batches import Inputs

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/photo-assignment.json"


def assign(z: Tensor) -> Tensor:
    """Abstain per row when an equally strong solution can change its match."""
    if z.ndim != 2 or len(z) < 2 or z.size(1) != len(z) or not torch.isfinite(z).all():
        raise ValueError("Expected a finite square matrix")
    costs = -z.detach().cpu().double().numpy()
    rows, cols = linear_sum_assignment(costs)
    optimum = costs[rows, cols].sum()
    answer = torch.from_numpy(cols.copy())
    for i, j in zip(rows, cols, strict=True):
        value = costs[i, j]
        costs[i, j] = float("inf")
        alt = linear_sum_assignment(costs)
        if costs[alt].sum() - optimum <= 1e-8:
            answer[i] = -1
        costs[i, j] = value
    return answer


def centre(z: Tensor) -> Tensor:
    # A row or column offset adds the same constant to every complete assignment.
    z = z.double()
    z = z - z.mean(-1, keepdim=True)
    z = z - z.mean(-2, keepdim=True)
    return z / z.square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-8)


def combine(a: Tensor, b: Tensor) -> Tensor:
    return (centre(a) + centre(b)) / 2


def checked(z: Tensor, bank: int) -> Tensor:
    matches = []
    for k, score in enumerate(z):
        result = assign(score)
        order = torch.arange(len(score)).roll(1 + k + 9 * bank)
        after = assign(score[:, order])
        if not torch.equal(result, torch.where(after < 0, -1, order[after])):
            raise ValueError("Order changed the optimum")
        matches.append(result)
    return torch.stack(matches)


def run(root: Path, trial: Path, out: Path) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(834)
    out.mkdir(exist_ok=False)
    spec = read(POLICY)
    lock = read(trial / "lock.json")
    config = read(POLICY.with_name("photo-interior.json"))
    seam = root / "seam-photos/seam.pt"
    manifest = root / "field07-lock.json"
    if (
        digest(trial / "results.json") != spec["replay"]
        or digest(trial / "training.json") != spec["training"]
        or digest(trial / "lock.json") != read(trial / "results.json")["lock"]
        or digest(trial / "candidate.pt") != lock["checkpoint"]
        or digest(manifest) != lock["manifest"]
        or digest(POLICY.with_name("photo-interior.json")) != lock["policy"]
        or digest(seam) != config["training"]
    ):
        raise ValueError("Different input data or weights")
    reference = read(trial / "results.json")
    history = read(trial / "training.json")
    photos = read(manifest)
    validate_lock(photos)
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, trial / "candidate.pt", None, with_prior=True)
    parent = online.model.eval().requires_grad_(False)
    if source != lock["source"]:
        raise ValueError("Parent model mismatch")
    progress(out, "Checking training photos")
    hashes = torch.load(seam, weights_only=True, map_location="cpu")["photos"]
    train = warmup(verified_training(root / "external/photos", hashes))
    net = head(train[0])
    if fingerprint(net) != history["initial"]:
        raise ValueError("Different starting point")
    for event in fit(net, train, 160, 0.003):
        if event != history["history"][event["step"] - 1]:
            raise ValueError("Training did not reproduce")
        if event["step"] % 10 == 0:
            progress(out, "Reproducing training", **event)
    net.eval()
    adaptive = deepcopy(net)
    src.test_cities.append("interior")
    decisions: dict[str, list[Tensor]] = {}
    feedback: list[dict] = []
    for i in range(3):

        def bank(k: int) -> Tensor:
            return load_bank(
                root / "external/commons-field", photos["selected"][64 * k : 64 * (k + 1)]
            )

        progress(out, "Checking test bank", bank=i + 1, hash=fingerprint(adaptive))
        cubes = bank(i)
        src.maps["interior"] = resize(crop(cubes))
        features = src.panorama("interior", torch.Generator().manual_seed(9483), 1.0, 0.0)
        x = compare(cubes)
        a = parent({"panorama": features})["panorama"].reshape(6, 64, 64)
        b = predict(net, x)
        c = predict(adaptive, x)
        scores = {"cropped": a, "fixed": b, "adaptive": c}
        for k, s in scores.items():
            if count(s).tolist() != reference["decisions"][k][i]:
                raise ValueError("Changed pre-assignment results")
        scores.update(joint=combine(a, b), online=combine(a, c))
        for k, v in scores.items():
            decisions.setdefault(k, []).append(checked(v, i))
        progress(
            out,
            "Assigned before feedback",
            bank=i + 1,
            hash=fingerprint(adaptive),
            updates=len(feedback),
            correct={
                k: int((values[-1] == torch.arange(64)).sum()) for k, values in decisions.items()
            },
        )
        if i < 2:
            feedback.append(shadow(adaptive, compare(bank(3 + i))))
            if feedback[-1] != reference["events"][i]:
                raise ValueError("Different feedback update")
    if (
        fingerprint(parent) != source["digest"]
        or fingerprint(net) != history["history"][-1]["hash"]
    ):
        raise ValueError("Fixed model changed")
    results = {k: torch.stack(v) for k, v in decisions.items()}
    metrics = {k: grade(v == torch.arange(64)) for k, v in results.items()}
    fixed = metrics["joint"]
    updated = metrics["online"]
    passed = fixed["passed"] and updated["passed"] and updated["correct"] >= fixed["correct"]
    summary = progress(
        out,
        "Complete",
        passed=passed,
        scores=metrics,
        hash=fingerprint(adaptive),
        step=source["step"],
    )
    save(
        out,
        "results",
        dict(
            policy=digest(POLICY),
            progress=summary,
            training=spec["training"],
            events=feedback,
            assignments={k: v.tolist() for k, v in results.items()},
            permutations=90,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "trial", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.trial, args.out)
