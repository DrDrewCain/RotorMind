"""Fit a small time-frequency encoder to the same command vectors and local PCM corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import THRESHOLD, TEMPERATURE, prototypes
from .train_audio_input import clips


class AcousticEncoder(nn.Module):
    """Learn spectrotemporal patches and retain their order in the utterance."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 2
        for width in (16, 32, 64, 96):
            layers.extend(
                (
                    nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                )
            )
            channels = width
        self.net = nn.Sequential(*layers)
        self.project = nn.Sequential(
            nn.Linear(96 * 4 * 2, 192), nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.18), nn.Linear(192, 896)
        )

    def forward(self, power: Tensor) -> tuple[Tensor, Tensor]:
        peak = power.amax((1, 2), keepdim=True).clamp_min(1e-10)
        level = (power / peak).clamp_min(1e-7).log()
        centered = level - level.mean(1, keepdim=True)
        # The second channel suppresses stationary narrow-band interference.
        x = self.net(torch.stack(((level + 9) / 4, centered / 2), dim=1))
        pooled = F.adaptive_avg_pool2d(x, (4, 2))
        return F.normalize(self.project(pooled.flatten(1)), dim=1), centered.sigmoid()


def augment(power: Tensor) -> Tensor:
    n, t, b = power.shape

    def rand() -> Tensor:
        return torch.rand(n, 1, 1)

    x = torch.linspace(-1, 1, b)[None, None, :] * (0.85 + 0.30 * rand())
    y = torch.linspace(-1, 1, t)[None, :, None] * (0.90 + 0.22 * rand()) + 0.16 * (rand() - 0.5)
    grid = torch.stack((x.expand(n, t, b), y.expand(n, t, b)), dim=3)
    warped = F.grid_sample(power[:, None], grid, align_corners=True, padding_mode="border")[:, 0]
    bins = torch.arange(b).view(1, 1, -1)
    frames = torch.arange(t).view(1, -1, 1)
    drop = ((bins - b * rand()).abs() <= 2 * rand()) | ((frames - t * rand()).abs() <= 4 * rand())
    return torch.where(drop, warped.mean(1, keepdim=True), warped)


@torch.no_grad()
def dev(model: AcousticEncoder, keys: Tensor, x: Tensor, y: Tensor) -> tuple[float, float]:
    outputs = torch.cat([model.eval()(chunk)[0] for chunk in x.split(64)])
    prob, index = (TEMPERATURE * outputs @ keys.T).softmax(-1).max(1)
    picked = torch.where(prob >= THRESHOLD, index, 0)
    return float((picked[y > 0] == y[y > 0]).float().mean()), float((picked[y == 0] == 0).float().mean())


def train(root: Path, out: Path, epochs: int) -> None:
    if epochs < 1:
        raise ValueError("Expected positive epochs")
    torch.manual_seed(513)
    torch.set_num_threads(3)
    index = json.loads((root / "commands/index.json").read_bytes())
    identity = json.loads((root / "states.json").read_bytes())
    splits: dict[str, str] = {}
    for row in index:
        if splits.setdefault(row["speaker"], row["split"]) != row["split"]:
            raise ValueError("Overlapping voices")
    if len({r["sha256"] for r in index}) != len(index):
        raise ValueError("Repeated audio")
    keys = prototypes(torch.tensor(identity["states"]))
    out.mkdir(exist_ok=False)
    print(
        json.dumps(
            dict(
                epoch=0,
                train=sum(r["split"] == "train" for r in index),
                validation=sum(r["split"] == "validation" for r in index),
            )
        ),
        flush=True,
    )
    clean, y, noisy, signal, noise, _ = clips(root / "commands", "train", index, 513)
    vc, vy, vn, *_ = clips(root / "commands", "validation", index, 991)
    model = AcousticEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.003, total_steps=epochs, pct_start=0.15)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(y)).split(80):
            # Batch normalization needs at least two samples in a training batch.
            if len(ids) < 2:
                continue
            n = len(ids)
            extra = noise[torch.randint(len(noise), (n,))]
            power = torch.where(torch.rand(n, 1, 1) < 0.5, clean[ids], signal[ids])
            scale = power.mean((1, 2), keepdim=True) / extra.mean((1, 2), keepdim=True).clamp_min(1e-10)
            level = 10 ** (0.55 - 2.45 * torch.rand(n, 1, 1))
            mix = power + extra * scale * level
            sounds = augment(torch.where(torch.rand(n, 1, 1) < 0.25, noisy[ids], mix))
            z, _ = model(sounds)
            loss = F.cross_entropy(TEMPERATURE * z @ keys.T, y[ids], label_smoothing=0.01)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        clear, cr = dev(model, keys, vc, vy)
        mixed, nr = dev(model, keys, vn, vy)
        stats = dict(epoch=epoch, epochs=epochs, clean=clear, noisy=mixed, clean_rejection=cr, noisy_rejection=nr)
        print(json.dumps(stats), flush=True)
        score = clear + mixed + cr + nr
        if min(cr, nr) >= 0.9 and score > best:
            best = score
            torch.save(
                dict(model=model.state_dict(), manifest=identity["manifestHash"], stats=stats), out / "audio.tmp"
            )
            (out / "audio.tmp").replace(out / "audio.pt")
    if best < 0:
        raise ValueError("No candidate passed unknown rejection")


def combine_audio(primary: Tensor, detail: Tensor, keys: Tensor) -> Tensor:
    """Fuse a temporal and spectrogram embedding. Preserve explicit unknown votes."""
    combined = F.normalize(primary + detail, dim=1)
    unknown = (primary @ keys.T).argmax(1, keepdim=True) == 0
    return torch.where(unknown, primary, combined)


def load_patch(path: Path, manifest: str) -> AcousticEncoder:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["manifest"] != manifest:
        raise ValueError("Acoustic checkpoint belongs to another command space")
    model = AcousticEncoder()
    model.load_state_dict(record["model"])
    if not all(t.isfinite().all() for t in model.state_dict().values()):
        raise ValueError("Non-finite audio weights")
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    train(args.root, args.out, args.epochs)
