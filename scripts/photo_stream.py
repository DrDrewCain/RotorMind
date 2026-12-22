"""Evaluate a fixed candidate and a separate online copy on locked photographs."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn

from .aerial_replay import measure
from .flight_recall import report
from .live_transfer import bound_updates
from .live_world import initialize
from .photo_audit import count_unique
from .photo_screen import POLICY, pixels, projected, read
from .recorded_words import digest
from .turn_trial import save
from .world_adapter import Online, fingerprint
from .world_batches import Inputs


def grade(ok: Tensor) -> dict:
    if ok.shape != (3, 6, 64) or ok.dtype != torch.bool:
        raise ValueError("Need three complete banks of six binary results per scene")
    scores = ok.double()
    # Reuse a photo's six decisions together in every bootstrap sample.
    draw = torch.randint(64, (10000, 3, 64), generator=torch.Generator().manual_seed(834))
    counts = scores.sum(1)[torch.arange(3)[:, None], draw]
    interval = torch.quantile(counts.sum((1, 2)) / ok.numel(), scores.new_tensor([0.025, 0.975])).tolist()
    faces = scores.mean((0, 2)).tolist()
    banks = scores.mean((1, 2)).tolist()
    accuracy = float(scores.mean())
    return dict(
        correct=int(ok.sum()),
        n=ok.numel(),
        accuracy=accuracy,
        interval=interval,
        faces=faces,
        banks=banks,
        passed=min(accuracy, interval[0], *banks, *faces) >= 0.90,
    )


def validate_lock(lock: dict) -> None:
    rows = lock["selected"]
    if (
        lock["policy"] != digest(POLICY)
        or lock["prior"] != 384
        or not 0 <= lock["maximum_correlation"] < 0.985
        or [r["role"] for r in rows] != ["test"] * 192 + ["train"] * 128
        or any(len({r[k] for r in rows}) != 320 for k in ("pageid", "sha256", "projected"))
        or any(not r["pageid"].isdigit() for r in rows)
    ):
        raise ValueError("Incomplete, overlapping or modified photo stream")


def load_bank(folder: Path, rows: list[dict]) -> Tensor:
    cubes = []
    for row in rows:
        path = folder / ("commons_" + row["pageid"] + ".jpg")
        if digest(path) != row["sha256"]:
            raise ValueError("Original changed")
        cube, _ = pixels(path)
        if projected(cube) != row["projected"]:
            raise ValueError("Projection changed")
        cubes.append(cube)
    return torch.stack(cubes)


@torch.no_grad()
def hits(net: nn.Module, x: Tensor) -> Tensor:
    check = measure(net, x)
    logits = net({"panorama": x})["panorama"]
    ok = count_unique(logits, torch.arange(64))
    if check["faces"] != ok.sum(1).tolist():
        raise ValueError("Unstable decisions")
    return ok


def replay(online: Online, fixed: nn.Module, banks: list[Tensor], folder: Path, repeat: int) -> dict:
    results: dict[str, list[Tensor]] = {"fixed": [], "adaptive": []}
    events: list[dict] = []
    for k, x in enumerate(banks[:3]):
        for arm, net in (("fixed", fixed), ("adaptive", online.model)):
            results[arm].append(hits(net, x))
        ok = results["adaptive"][-1]
        message = dict(
            dataset=f"Replay {repeat} / bank {'ABC'[k]}",
            n=ok.numel(),
            accuracy=int(ok.sum()) / ok.numel(),
            fixed=int(results["fixed"][-1].sum()) / ok.numel(),
            changed=dict(correct=int(ok[4].sum()), n=64),
            updates=len(events),
            digest=online.digest,
        )
        report(**message)
        save(folder, "progress", message)
        if k < 2:
            before = online.digest
            event = online.update({"panorama": banks[3 + k]})
            changed = {name for name, v in event["changes"].items() if v != 0}
            if event["before"] != before or event["after"] == before or changed != {"panorama", "seam"}:
                raise ValueError("Incorrect scope of adaptation")
            events.append(event)
    decisions = {arm: torch.stack(values) for arm, values in results.items()}
    return dict(
        events=events,
        scores={arm: grade(ok) for arm, ok in decisions.items()},
        decisions={arm: ok.tolist() for arm, ok in decisions.items()},
    )


def run(root: Path, manifest: Path, out: Path, expected: str) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(834)
    if digest(manifest) != expected:
        raise ValueError("Unexpected photo manifest")
    lock = read(manifest)
    validate_lock(lock)
    out.mkdir(exist_ok=False)
    policy = read(POLICY)
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, root / "verified-joint-720/candidate.pt", None, with_prior=True)
    if (
        source["digest"] != policy["adapter"]
        or source["coreHash"] != policy["core"]
        or source["coreStep"] != 720
        or not src.seam
        or not src.plane
    ):
        raise ValueError("Different candidate")
    bound_updates(online)
    fixed = deepcopy(online.model).eval().requires_grad_(False)

    def encode(key: str, cubes: Tensor) -> Tensor:
        src.maps[key] = cubes
        try:
            return src.panorama(key, torch.Generator().manual_seed(9483), 1.0, 0.0)
        finally:
            del src.maps[key]

    banks = []
    for i in range(5):
        key = f"photo_{i}"
        (src.test_cities if i < 3 else src.train_cities).append(key)
        cubes = load_bank(root / "external/commons-field", lock["selected"][64 * i : 64 * (i + 1)])
        if i == 0:
            control = encode(key, cubes[:1].expand_as(cubes).clone())
            if hits(fixed, control).any():
                raise ValueError("Identical negative control gave a unique match")
        banks.append(encode(key, cubes))
    result = replay(deepcopy(online), fixed, banks, out, 1)
    if result != replay(online, fixed, banks, out, 2) or fingerprint(fixed) != source["digest"]:
        raise ValueError("Replays differ or fixed candidate changed")
    save(
        out,
        "results",
        dict(
            **result,
            source=source,
            manifest=expected,
            controls=dict(permutations=3, identicalCorrect=0, identicalQueries=384, replays=2),
            passed=all(v["passed"] for v in result["scores"].values()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lock-digest", required=True)
    args = parser.parse_args()
    run(args.root, args.manifest, args.out, args.lock_digest)
