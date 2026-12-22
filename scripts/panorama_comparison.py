"""Compare both panorama matchers on a single checkpoint and the same six banks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn

from .live_world import combine, initialize
from .photo_audit import count_unique
from .world_adapter import feedback
from .world_batches import Inputs, validation


@torch.no_grad()
def compare(net: nn.Module, probes: list[Tensor]) -> dict:
    if len(probes) != 6 or any(b.shape != (6, 64, 64, 117) for b in probes):
        raise ValueError("Expected six complete panorama banks with plane features")
    base, after = [], []
    seeds = (139, 164, 348)
    net.eval()
    for i, b in enumerate(probes):
        batch = {"panorama": b}
        ordinary = net({"panorama": b[..., :116]})
        updated = net(batch)
        base.append(feedback(ordinary, batch)[0])
        after.append(feedback(updated, batch)[0])
        logits = updated["panorama"]
        hits = count_unique(logits, torch.arange(64))
        for seed in seeds:
            order = torch.randperm(64, generator=torch.Generator().manual_seed(seed + i * 10))
            shuffled = net({"panorama": b[:, :, order]})["panorama"]
            if not torch.equal(count_unique(shuffled, order), hits) or not torch.allclose(
                shuffled, logits[:, order], rtol=1e-4, atol=1e-4
            ):
                raise ValueError("Scores depend on candidate order")
    candidate = combine(after)
    correct, total = candidate["panorama"]
    return dict(
        legacy=combine(base),
        candidate=candidate,
        per_bank=[row["panorama"] for row in after],
        shuffles_verified=len(seeds),
        threshold=0.9,
        passed=correct * 10 >= total * 9,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(834)
    inputs = Inputs(args.root, args.root / "world-frames")
    online, source = initialize(inputs, args.initial, None)
    probes = [b["panorama"] for b in validation(inputs)[0] if "panorama" in b]
    report = compare(online.model, probes)
    report["source"] = source
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
