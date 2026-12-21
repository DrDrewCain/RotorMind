"""Score a missing cube face using visible neighbours and the frozen encoder."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .train_panorama import (
    DESTINATION,
    FACES,
    WIDTH,
    encoder,
    masked,
    observations,
    scores,
    yaw_views,
)

FORWARD = torch.tensor([[0, 0, -1], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
UP = torch.tensor([[0, 1, 0]] * 4 + [[0, 0, 1], [0, 0, -1]])
RIGHT = torch.linalg.cross(FORWARD, UP)


def edges(cubes: Tensor, face: int) -> tuple[Tensor, Tensor]:
    """Build matching strips on the two sides of each seam in WebGL row order."""
    size = cubes.size(2)
    if size != cubes.size(3) or size < 2:
        raise ValueError("Expected square faces")
    visible: list[Tensor] = []
    candidate: list[Tensor] = []
    for side in (RIGHT[face], -RIGHT[face], UP[face], -UP[face]):
        other = int((FORWARD @ side).argmax())
        tangent = torch.linalg.cross(FORWARD[face], side)
        rays = size * (FORWARD[face] + side) + torch.arange(1 - size, size, 2)[:, None] * tangent
        for dest, i in ((visible, other), (candidate, face)):
            row = ((rays @ UP[i] + size) // 2).clamp(0, size - 1)
            col = ((rays @ RIGHT[i] + size) // 2).clamp(0, size - 1)
            dest.append(cubes[:, i, row, col])
    return torch.stack(visible, 1), torch.stack(candidate, 1)


@torch.no_grad()
def features(net: nn.Module, predictor: nn.Module, path: Path) -> Tensor:
    views = observations(path)
    if len(views) != 64:
        raise ValueError("Expected 64 poses per map")
    pixels = (
        torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
        .float()
        .reshape(-1, 6, 8, 8, 3)
    )
    rotations = net(yaw_views(views)).chunk(4)
    faces = []
    for face in range(FACES):
        logits = []
        for rotation, encoded in enumerate(rotations):
            index = (face - rotation) % 4 if face < 4 else face
            logits.append(scores(predictor(masked(encoded, index)), encoded[:, index]))
        a, b = edges(pixels / 255, face)
        diff = (a[:, None] - b[None]).abs()
        seam = diff.mean((3, 4))
        gradient = (a.diff(dim=2)[:, None] - b.diff(dim=2)[None]).abs().mean((3, 4))
        # No query accesses its own hidden face. All candidates come from the same bank.
        faces.append(
            torch.cat(
                (
                    torch.stack(logits).mean(0).unsqueeze(-1),
                    logits[0].unsqueeze(-1),
                    torch.log1p(seam * 100),
                    torch.log1p(gradient * 100),
                    torch.log1p(diff.mean((2, 3)) * 100),
                    diff.amax((2, 3, 4)).unsqueeze(-1),
                    (diff < 0.025).float().mean((2, 3, 4)).unsqueeze(-1),
                ),
                -1,
            )
        )
    return torch.stack(faces)


def metrics(logits: Tensor) -> dict:
    ranks = (logits >= logits.diagonal(dim1=1, dim2=2).unsqueeze(-1)).sum(2)
    return {
        "queries": ranks.numel(),
        "top1": float((ranks == 1).float().mean()),
        "top5": float((ranks <= 5).float().mean()),
        "mean_rank": float(ranks.float().mean()),
    }


def backbone(path: Path) -> tuple[nn.Module, nn.Module]:
    state = torch.load(path / "training.pt", weights_only=True)
    net = encoder()
    predictor = nn.Sequential(nn.Linear(FACES * (WIDTH + 1), 96), nn.GELU(), nn.Linear(96, WIDTH))
    net.load_state_dict(state["encoder"])
    predictor.load_state_dict(state["predictor"])
    return net.eval(), predictor.eval()


def run(folder: Path, model: Path, output: Path, holdout: list[Path]) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(229)
    net, predictor = backbone(model)
    log = json.loads((model / "training.json").read_text())
    files = sorted(folder.glob("*.rgb"))
    digests = {f.stem: sha256(f.read_bytes()).hexdigest() for f in files}
    for p in files:
        digest = digests[p.stem]
        if digest != log["datasets"].get(p.stem) and p.stem != log["holdout"]:
            raw = torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.uint8).view(
                -1, FACES, 192
            )
            digest = sha256(yaw_views(raw).numpy().tobytes()).hexdigest()
        if digest != log["datasets"].get(p.stem):
            raise ValueError("Different encoder data")
    if set(digests) != set(log["datasets"]):
        raise ValueError("Missing encoder map")
    if len({p.stem for p in files + holdout}) != len(files + holdout):
        raise ValueError("Overlapping cities")
    # Disallow renamed copies and collisions at the pose level, including yaw.
    seen: set[bytes] = set()
    for path in files + holdout:
        raw = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).view(-1, FACES, 192)
        for pose in raw:
            group = {sha256(p.numpy().tobytes()).digest() for p in yaw_views(pose.unsqueeze(0))}
            if group & seen:
                raise ValueError("Overlapping panorama poses")
            seen.update(group)
    output.mkdir(parents=True, exist_ok=False)
    train = torch.cat([features(net, predictor, p) for p in files if p.stem != log["holdout"]])
    valid = features(net, predictor, folder / (log["holdout"] + ".rgb"))
    epochs = 35
    print(
        json.dumps({"epoch": 0, "epochs": epochs, "train": train.size(0) * 64, "validation": 384}),
        flush=True,
    )
    match = nn.Sequential(nn.Linear(train.size(-1), 32), nn.GELU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(match.parameters(), lr=0.007)
    rows = train.flatten(0, 1)
    targets = torch.arange(64).repeat(train.size(0))
    best = -1.0
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(rows)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(match(rows[ids]).squeeze(-1), targets[ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = metrics(match(valid).squeeze(-1))
        print(json.dumps({"epoch": epoch, "epochs": epochs, **score}), flush=True)
        if score["top1"] > best:
            selected, best = epoch, score["top1"]
            torch.save(match.state_dict(), output / "matcher.pt")
    match.load_state_dict(torch.load(output / "matcher.pt", weights_only=True))
    report: dict = {"selected": selected, "validation": log["holdout"], "cities": {}}
    with torch.no_grad():
        for p in holdout:
            h = features(net, predictor, p)
            counts = [len(face.unique(dim=0)) for face in observations(p).unbind(1)]
            report["cities"][p.stem] = {
                "unique_by_face": counts,
                "before": metrics(h[:, :, :, 1]),
                "after": metrics(match(h).squeeze(-1)),
            }
    (output / "matches.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": selected, "after": best}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("holdout", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, default=DESTINATION)
    args = parser.parse_args()
    run(args.folder, args.model, args.output, args.holdout)
