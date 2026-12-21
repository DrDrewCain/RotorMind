"""Train a camera matcher on aligned raw and pooled samples from the same exposures."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .panorama_match import DESTINATION, backbone, edges, features, metrics


def read_pair(path: Path) -> Tensor:
    data = path.with_suffix(".rgb64").read_bytes()
    if len(data) != 64 * 6 * 64 * 64 * 3:
        raise ValueError("Expect 64 full resolution cubes")
    rgb = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(64, 6, 64, 64, 3)
    tiles = rgb.reshape(64, 6, 8, 8, 8, 8, 3).sum((3, 5))
    if ((tiles + 32) // 64).byte().numpy().tobytes() != path.read_bytes():
        raise ValueError("Full resolution and pooled views do not match")
    return rgb


def rim_features(rgb: Tensor, face: int) -> Tensor:
    query, bank = edges(rgb.float(), face)
    diff = (query[:, None] - bank[None]).abs()
    mean = diff.mean((3, 4))
    signs = (query.diff(dim=2)[:, None] - bank.diff(dim=2)[None]).abs()
    # Fine colour continuity is strong on sky. Visible edges need a robust
    # penalty when a one-pixel shift crosses a roof or a window frame.
    return torch.cat(
        (
            mean.log1p(),
            signs.mean((3, 4)).log1p(),
            diff.clamp_max(12).mean((3, 4)).log1p(),
            diff.log1p().mean((3, 4)),
            (diff <= 2).float().mean((3, 4)),
        ),
        -1,
    )


def classifier(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))


def run(folder: Path, base: Path, out: Path, encoder: Path) -> None:
    torch.manual_seed(171)
    torch.set_num_threads(2)
    net, predictor = backbone(encoder)
    prior = classifier(15)
    prior.load_state_dict(torch.load(base, weights_only=True))
    info = json.loads((encoder / "training.json").read_text())
    files = sorted(folder.glob("*.rgb"))
    validation = info["holdout"]
    train = [p for p in files if p.stem in info["datasets"] and p.stem != validation]
    test = [p for p in files if p.stem not in info["datasets"]]
    if not train or not test:
        raise ValueError("Need training and unseen maps")
    out.mkdir(parents=True, exist_ok=False)
    seen: set[bytes] = set()
    fingerprints = {}

    def paired(path: Path) -> tuple[Tensor, list[int]]:
        rgb = read_pair(path)
        fingerprints[path.stem] = sha256(rgb.numpy().tobytes()).hexdigest()
        for item in rgb:
            key = sha256(item.numpy().tobytes()).digest()
            if key in seen:
                raise ValueError("Repeated panorama")
            seen.add(key)
        pooled = features(net, predictor, path)
        detail = torch.stack([rim_features(rgb, i) for i in range(6)])
        unique = [
            len({sha256(t.numpy().tobytes()).digest() for t in face}) for face in rgb.unbind(1)
        ]
        return torch.cat((pooled, detail), -1), unique

    epochs = 32
    print(
        json.dumps(dict(epoch=0, train=len(train) * 384, validation=384, epochs=epochs)), flush=True
    )
    rows = torch.cat([paired(p)[0] for p in train]).flatten(0, 1)
    valid, _ = paired(folder / (validation + ".rgb"))
    model = classifier(rows.size(-1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    labels = torch.arange(64).repeat(len(rows) // 64)
    selected, best = 0, -1.0
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(rows)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(rows[ids]).squeeze(-1), labels[ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = metrics(model(valid).squeeze(-1))
        print(json.dumps(dict(epoch=epoch, epochs=epochs, **score)), flush=True)
        if score["top1"] > best:
            selected, best = epoch, score["top1"]
            torch.save(model.state_dict(), out / "detail.pt")
    model.load_state_dict(torch.load(out / "detail.pt", weights_only=True))
    cities = {}
    with torch.no_grad():
        for p in test:
            x, unique = paired(p)
            cities[p.stem] = dict(
                unique_by_face=unique,
                before=metrics(prior(x[..., :15].contiguous()).squeeze(-1)),
                after=metrics(model(x).squeeze(-1)),
            )
    report = dict(
        validation=validation,
        selected=selected,
        cities=cities,
        training=[p.stem for p in train],
        sha256=fingerprints,
        baseline=sha256(base.read_bytes()).hexdigest(),
    )
    (out / "matches.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(selected=selected, after=best)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--encoder", type=Path, default=DESTINATION)
    args = parser.parse_args()
    run(args.folder, args.baseline, args.output, args.encoder)
