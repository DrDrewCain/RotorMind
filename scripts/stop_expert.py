"""Train an optional stop-versus-other acoustic expert on recorded words only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .recorded_words import V2, digest

WORDS = "backward bed bird cat dog down eight five follow forward four go happy house learn left marvin nine no off on one right seven sheila six stop three tree two up visual wow yes zero".split()
STOP = WORDS.index("stop")


def load(folder: Path, split: str) -> tuple[Tensor, Tensor]:
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unknown split")
    data = json.loads((folder / "source.json").read_bytes())
    if data["archive"] != V2:
        raise ValueError("Unknown recording source")
    meta = data["folds"][split]
    index = folder / (split + ".json")
    file = folder / (split + ".pt")
    if digest(index) != meta["index"] or digest(file) != meta["tensor"]:
        raise ValueError("Changed dataset")
    y = torch.tensor([WORDS.index(r["word"]) for r in json.loads(index.read_bytes())])
    power = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
    if power.shape != (len(y), 128, 64) or set(y.tolist()) != set(range(len(WORDS))):
        raise ValueError("Incomplete speech fold")
    return power, y


def normalize(power: Tensor) -> Tensor:
    db = power.clamp_min(1e-10).log()
    clipped = torch.maximum(db, db.amax((1, 2), keepdim=True) - 15)
    return ((clipped - clipped.mean(1, keepdim=True)) / 3).transpose(1, 2)


def network() -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 64
    for width in (64, 96, 128, 160):
        layers.extend(
            [
                nn.Conv1d(channels, width, 5, stride=2, padding=2, bias=False),
                nn.BatchNorm1d(width),
                nn.SiLU(),
                nn.Conv1d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm1d(width),
                nn.SiLU(),
                nn.Dropout1d(0.10),
            ]
        )
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(2), nn.Flatten(), nn.Linear(320, len(WORDS)))


def rates(accepted: Tensor, positive: Tensor) -> tuple[float, float]:
    if not positive.any() or positive.all() or accepted.shape != positive.shape:
        raise ValueError("Need both positive and negative examples")
    return float(accepted[positive].float().mean()), float((~accepted[~positive]).float().mean())


@torch.no_grad()
def evaluate(net: nn.Module, power: Tensor, y: Tensor) -> dict:
    z = torch.cat([net.eval()(normalize(p)) for p in power.split(128)])
    prob = z.softmax(-1)[:, STOP]
    recall, rejection = rates(prob >= 0.80, y == STOP)
    return dict(
        recall=recall, rejection=rejection, accuracy35=float((z.argmax(-1) == y).float().mean())
    )


def train(folder: Path, out: Path, epochs: int) -> None:
    torch.manual_seed(412)
    torch.set_num_threads(3)
    x, y = load(folder, "train")
    v, vy = load(folder, "validation")
    out.mkdir(exist_ok=False)
    print(json.dumps(dict(epoch=0, train=len(y), validation=len(vy))), flush=True)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=epochs, steps_per_epoch=(len(y) + 127) // 128
    )
    weights = torch.ones(len(WORDS))
    weights[STOP] = 3.0
    best = -1.0
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(y)).split(128):
            z = net(normalize(x[ids]))
            loss = F.cross_entropy(z, y[ids], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        metrics = evaluate(net, v, vy)
        print(json.dumps(dict(epoch=epoch, epochs=epochs, **metrics)), flush=True)
        score = metrics["recall"] + metrics["rejection"] + 0.3 * metrics["accuracy35"]
        if score > best and metrics["rejection"] >= 0.99:
            best = score
            torch.save(
                dict(
                    model=net.state_dict(),
                    epoch=epoch,
                    metrics=metrics,
                    source=digest(folder / "source.json"),
                ),
                out / "stop.tmp",
            )
            (out / "stop.tmp").replace(out / "stop.pt")
    if best < 0:
        raise ValueError("Rejection below 99%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=26)
    args = parser.parse_args()
    train(args.folder, args.out, args.epochs)
