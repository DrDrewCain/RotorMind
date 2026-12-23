"""Train ToroMind's masked-view encoder from local, six-face simulator captures."""
import argparse
import copy
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FACES = 6
INPUT = 8 * 8 * 3
WIDTH = 16
DESTINATION = Path("checkpoints/minimac-13-moe-jepa")


def yaw_views(pixels: Tensor) -> Tensor:
    """Rotate each cube through all four compass headings in WebGL row order."""
    turns = [pixels]
    for yaw in (1, 2, 3):
        rotated = pixels.clone()
        rotated[:, :4] = pixels[:, :4].roll(-yaw, dims=1)
        # The up and down cameras have opposite up vectors.
        for face, angle in ((4, yaw), (5, -yaw)):
            square = pixels[:, face].reshape(-1, 8, 8, 3)
            rotated[:, face] = torch.rot90(square, angle, dims=(1, 2)).flatten(1)
        turns.append(rotated)
    return torch.cat(turns)


def observations(path: Path, *, yaw_augment: bool = False) -> Tensor:
    raw = path.read_bytes()
    if not raw or len(raw) % (FACES * INPUT):
        raise ValueError(f"Incomplete cube views in {path}")
    pixels = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, FACES, INPUT)
    if yaw_augment:
        pixels = yaw_views(pixels)
    # Same perspective-to-solid-angle Jacobian as the browser encoder.
    axis = (torch.arange(8) - 3.5) / 4
    area = (1 + axis.square()[:, None] + axis.square()[None, :]).pow(-1.5)
    return (pixels.float() / 127.5 - 1) * area.flatten().repeat_interleave(3)


def split(folder: Path, holdout: str, *, yaw_augment: bool = False) -> tuple[Tensor, Tensor]:
    files = sorted(folder.glob("*.rgb"))
    test = [path for path in files if path.stem == holdout]
    if len(test) != 1 or len(files) < 2:
        raise ValueError("Need a separate training map and one held-out map")
    train = torch.cat([observations(p, yaw_augment=yaw_augment) for p in files if p not in test])
    valid = observations(test[0])
    combined = torch.cat((train, valid)).flatten(1)
    poses = len(train) // (4 if yaw_augment else 1)
    if combined.unique(dim=0).size(0) != len(combined) or min(poses, len(valid)) < 8:
        raise ValueError("Expected at least eight distinct views per split with no overlap")
    return train, valid


def encoder() -> nn.Sequential:
    return nn.Sequential(nn.Linear(INPUT, 48), nn.Tanh(), nn.Linear(48, WIDTH), nn.Tanh())


def masked(views: Tensor, face: int) -> Tensor:
    # Fixed slots convey relative bearing. The missing face never reaches the predictor.
    missing = F.one_hot(torch.tensor(face), FACES).to(views.dtype).expand(len(views), -1)
    visible = views * (1 - missing.unsqueeze(-1))
    return torch.cat((visible.flatten(1), missing), dim=1)


def scores(prediction: Tensor, target: Tensor) -> Tensor:
    return F.normalize(prediction) @ F.normalize(target).T / 0.12


@torch.no_grad()
def evaluate(net: nn.Module, predictor: nn.Module, views: Tensor) -> dict[str, float]:
    # A query competes only against other views of the same bearing and city.
    encoded = net(views)
    labels = torch.arange(len(views))
    ranks = []
    losses = []
    for face in range(FACES):
        logits = scores(predictor(masked(encoded, face)), encoded[:, face])
        # Count ties against the query so constant representations cannot win.
        ranks.append((logits >= logits.diag()[:, None]).sum(1))
        losses.append(F.cross_entropy(logits, labels))
    rank = torch.cat(ranks).float()
    return {"loss": float(torch.stack(losses).mean()), "top1": float((rank == 1).float().mean()),
            "top5": float((rank <= 5).float().mean()), "mean_rank": float(rank.mean()),
            "feature_spread": float(encoded.std(dim=0).mean())}


def train(folder: Path, holdout: str, output: Path, epochs: int, seed: int, *, yaw_augment: bool = False) -> None:
    if not 1 <= epochs <= 1000:
        raise ValueError("Choose 1 to 1000 epochs")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    data, test = split(folder, holdout, yaw_augment=yaw_augment)
    poses = len(data) // (4 if yaw_augment else 1)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("vision.bin", "training.json", "training.pt")):
        raise FileExistsError("Choose a fresh output directory to preserve earlier runs")
    net = encoder()
    teacher = copy.deepcopy(net).requires_grad_(False)
    predictor = nn.Sequential(nn.Linear(FACES * (WIDTH + 1), 96), nn.GELU(), nn.Linear(96, WIDTH))
    decoder = nn.Linear(WIDTH, INPUT)
    params = [*net.parameters(), *predictor.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.002)
    start = evaluate(net, predictor, test)
    print(json.dumps({"epoch": 0, "epochs": epochs, "train": len(data), "training_poses": poses, "holdout": holdout,
                      "validation": len(test), "baseline": start}), flush=True)
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for face in torch.randperm(FACES).tolist():
            for ids in torch.randperm(len(data)).split(64):
                if len(ids) < 2:
                    continue
                batch = data[ids]
                target = teacher(batch[:, face])
                representations = net(batch)
                predicted = predictor(masked(representations, face))
                logits = scores(predicted, target)
                contrast = F.cross_entropy(logits, torch.arange(len(ids)))
                # Retain local appearance alongside the shared context signal.
                reconstruction = F.mse_loss(decoder(representations), batch)
                loss = contrast + 2 * reconstruction
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    for slow, fast in zip(teacher.parameters(), net.parameters(), strict=True):
                        slow.lerp_(fast, 0.02)
                losses.append(float(contrast.detach()))
        row = {"epoch": epoch, "epochs": epochs, "train_loss": sum(losses) / len(losses)}
        history.append(row)
        print(json.dumps(row), flush=True)
    final = evaluate(net, predictor, test)
    binary = b"".join(p.detach().numpy().astype("<f4").tobytes() for p in net.parameters())
    result = {"model": "ToroMind v1", "epochs": epochs, "seed": seed,
              "training_poses": poses, "yaw_augment": yaw_augment,
              "train": len(data), "holdout": holdout, "validation": len(test),
              "queries": len(test) * FACES, "chance_top1": 1 / len(test),
              "datasets": {p.stem: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.rgb"))},
              "before": start, "after": final, "encoder_parameters": len(binary) // 4,
              "sha256": sha256(binary).hexdigest()}
    torch.save({"encoder": net.state_dict(), "target": teacher.state_dict(),
                "predictor": predictor.state_dict(), "decoder": decoder.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()}, output / "training.pt")
    (output / "training.json").write_text(json.dumps({**result, "history": history}, indent=2) + "\n")
    (output / "vision.bin").write_bytes(binary)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--holdout", default="Seattle")
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--yaw-augment", action="store_true", help="Train on four headings per pose, leaving validation unchanged")
    args = parser.parse_args()
    train(args.folder, args.holdout, args.output, args.epochs, args.seed, yaw_augment=args.yaw_augment)
