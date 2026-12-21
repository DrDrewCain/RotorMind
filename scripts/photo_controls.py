"""Counterfactual controls for the fixed arm, separate from the locked score."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor

from .live_world import initialize
from .panorama_match import edges
from .photo_audit import count_unique
from .photo_screen import read
from .photo_stream import grade, load_bank, validate_lock
from .recorded_words import digest
from .turn_trial import save
from .world_batches import Inputs


def edge_only(cubes: Tensor) -> Tensor:
    """No learned parameters, pose metadata or global assignment."""
    cost = []
    for i in range(6):
        a, b = edges(cubes.float(), i)
        cost.append(-torch.cdist(a.flatten(1), b.flatten(1), p=1))
    return torch.stack(cost)


def shift(cubes: Tensor, face: int, offset: int) -> tuple[Tensor, Tensor]:
    if not 0 <= face < 6 or not 0 < offset < len(cubes):
        raise ValueError("A different candidate is required for each query")
    changed = cubes.clone()
    order = torch.arange(len(cubes)).roll(offset)
    changed[:, face] = cubes[order, face]
    return changed, order


@torch.no_grad()
def audit(root: Path, manifest: Path, folder: Path) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(834)
    result = read(folder / "results.json")
    lock = read(manifest)
    validate_lock(lock)
    if digest(manifest) != result["manifest"]:
        raise ValueError("Manifest changed")
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, root / "verified-joint-720/candidate.pt", None, with_prior=True)
    if source != result["source"]:
        raise ValueError("Fixed checkpoint changed")
    net = online.model.eval()
    src.test_cities.append("counterfactual")

    def encode(cubes: Tensor) -> Tensor:
        src.maps["counterfactual"] = cubes
        return src.panorama("counterfactual", torch.Generator().manual_seed(9483), 1.0, 0.0)

    checks = []
    scores: dict[str, list[Tensor]] = {}
    for i in range(3):
        cubes = load_bank(root / "external/commons-field", lock["selected"][i * 64 : (i + 1) * 64])
        x = encode(cubes)
        logits = net({"panorama": x})["panorama"].view(6, 64, 64)
        for key, v in (("latent", x[..., 0]), ("edge", edge_only(cubes)), ("full", logits)):
            ok = count_unique(v.reshape(384, 64), torch.arange(64))
            scores.setdefault(key, []).append(ok)
        for face in range(6):
            moved, order = shift(cubes, face, 1 + i * 9 + face)
            after = net({"panorama": encode(moved)})["panorama"].view(6, 64, 64)[face]
            reference = logits[face][:, order]
            torch.testing.assert_close(after, reference, rtol=1e-4, atol=1e-4)
            predicted = after.argmax(1)
            if not torch.equal(order[predicted], logits[face].argmax(1)):
                raise ValueError("Decisions depend on source order")
            checks.append(
                dict(
                    bank=i,
                    face=face,
                    maxError=float((after - reference).abs().max()),
                    staleMatches=int((predicted == torch.arange(64)).sum()),
                )
            )
            print(checks[-1], flush=True)
    if torch.stack(scores["full"]).tolist() != result["decisions"]["fixed"]:
        raise ValueError("Unable to reproduce original decisions")
    save(
        folder,
        "controls",
        dict(checks=checks, scores={k: grade(torch.stack(v)) for k, v in scores.items()}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "folder"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.root, args.manifest, args.folder)
