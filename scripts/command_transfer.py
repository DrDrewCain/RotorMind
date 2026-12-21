"""Train a local command encoder against the existing 896-dimensional MoE keys.

An auxiliary phrase loss separates similar sounding requests during training.
Only the acoustic projection survives in the checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import TEMPERATURE, THRESHOLD, prototypes

from .train_audio_input import clips


class CommandEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = 128
        for channels in (96, 128, 160, 192):
            layers.extend(
                [
                    nn.Conv1d(width, channels, 5, stride=2, padding=2, bias=False),
                    nn.BatchNorm1d(channels),
                    nn.SiLU(),
                    nn.Conv1d(channels, channels, 3, padding=1, bias=False),
                    nn.BatchNorm1d(channels),
                    nn.SiLU(),
                    nn.Dropout1d(0.09),
                ]
            )
            width = channels
        self.temporal = nn.Sequential(*layers)
        self.project = nn.Sequential(
            nn.Linear(width * 4, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(256, 896),
        )

    def forward(self, power: Tensor) -> Tensor:
        # Contrast against each frequency's own long-term level rejects steady harmonics.
        level = (power / power.amax((1, 2), keepdim=True).clamp_min(1e-12)).clamp_min(1e-7).log()
        contrast = level - level.mean(1, keepdim=True)
        x = self.temporal(torch.cat([(level + 9) / 4, contrast / 2], 2).transpose(1, 2))
        pooled = torch.cat([F.adaptive_avg_pool1d(x, 3), x.amax(2, keepdim=True)], 2)
        return F.normalize(self.project(pooled.flatten(1)), dim=1)


def variants(power: Tensor) -> Tensor:
    """Small pitch and tempo changes about DC and the utterance midpoint."""
    n, t, b = power.shape
    out = [power]
    times = torch.linspace(-1, 1, t, device=power.device, dtype=power.dtype)
    bands = torch.linspace(0, 2, b, device=power.device, dtype=power.dtype)
    for pitch, speed in ((0.96, 0.94), (1.04, 1.06), (0.94, 1.06), (1.06, 0.94)):
        y, x = torch.meshgrid(times * speed, bands * pitch - 1, indexing="ij")
        grid = torch.stack((x, y), -1)[None].expand(n, -1, -1, -1)
        out.append(
            F.grid_sample(power[:, None], grid, align_corners=True, padding_mode="border")[:, 0]
        )
    return torch.stack(out)


def fuse(primary: Tensor, detail: Tensor, command: Tensor, keys: Tensor) -> Tensor:
    """Allow an unknown vote to be overridden only by two agreeing encoders."""
    a, b, c = [(t @ keys.T).argmax(dim=1, keepdim=True) for t in (primary, detail, command)]
    unknown = (
        ((a == 0) & (b != c))
        | ((b == 0) & (a != c))
        | ((c == 0) & (a != b))
        | ((a == 0) & (b == 0) & (c == 0))
    )
    return torch.where(unknown, keys[:1], F.normalize(primary + detail + command, dim=1))


def load_command(path: Path, manifest: str) -> CommandEncoder:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["manifest"] != manifest:
        raise ValueError("Different command manifest")
    net = CommandEncoder()
    net.load_state_dict(record["model"])
    if not all(t.isfinite().all() for t in net.state_dict().values()):
        raise ValueError("Non-finite command weights")
    return net.eval()


def check_split(rows: list[dict]) -> None:
    speakers: dict[str, str] = {}
    for r in rows:
        if speakers.setdefault(r["speaker"], r["split"]) != r["split"]:
            raise ValueError("Repeated speaker across splits")
    if len(rows) != len({r["sha256"] for r in rows}):
        raise ValueError("Repeated audio")


def quality(voice: float, parcel: float, rejection: float) -> float:
    if rejection < 0.90:
        return -1.0
    return min(voice, parcel) + 0.3 * (voice + parcel) + 0.15 * rejection


def vary_channel(power: Tensor) -> Tensor:
    """Vary smooth microphone response and tempo independently for each training clip."""
    n, t, b = power.shape

    def random(width: int) -> Tensor:
        return torch.rand(n, 1, width, device=power.device, dtype=power.dtype) - 0.5

    response = F.interpolate(random(7), size=b, mode="linear", align_corners=True)
    rate = F.interpolate(random(6), size=t, mode="linear", align_corners=True)
    time = (1 + 0.65 * rate).cumsum(2)
    time = 2 * (time - time[:, :, :1]) / (time[:, :, -1:] - time[:, :, :1]) - 1
    frequency = torch.linspace(-1, 1, b, device=power.device, dtype=power.dtype)
    grid = torch.stack((frequency.expand(n, t, b), time.transpose(1, 2).expand(n, t, b)), 3)
    return F.grid_sample(
        (power * (2.8 * response).exp())[:, None], grid, align_corners=True, padding_mode="border"
    )[:, 0]


def mixed_power(signal: Tensor, noise: Tensor) -> Tensor:
    n, t, b = signal.shape

    def rand() -> Tensor:
        return torch.rand(n, 1, 1)

    level = signal.mean((1, 2), keepdim=True) / noise.mean((1, 2), keepdim=True).clamp_min(1e-10)
    mix = signal + noise * level * 10 ** (0.6 - 2.4 * rand())
    # Warp pitch about zero frequency. The former centre pivot moved low bands out of range.
    x = (torch.linspace(0, 2, b)[None, None, :] * (0.84 + 0.32 * rand()) - 1).clamp(-1, 1)
    y = torch.linspace(-1, 1, t)[None, :, None] * (0.88 + 0.25 * rand()) + 0.21 * (rand() - 0.5)
    grid = torch.stack((x.expand(n, t, b), y.expand(n, t, b)), 3)
    shifted = F.grid_sample(mix[:, None], grid, padding_mode="border", align_corners=True)[:, 0]
    drop = (torch.arange(b)[None, None, :] - rand() * b).abs() < rand() * 2
    drop = drop | ((torch.arange(t)[None, :, None] - rand() * t).abs() < rand() * 5)
    return torch.where(drop, shifted.mean(1, keepdim=True), shifted)


@torch.no_grad()
def measure(net: CommandEncoder, keys: Tensor, x: Tensor, y: Tensor) -> dict:
    query = torch.cat([net.eval()(p) for p in x.split(80)])
    prob, index = (TEMPERATURE * query @ keys.T).softmax(-1).max(1)
    correct = torch.where(prob >= THRESHOLD, index, 0) == y

    def fraction(mask: Tensor) -> float:
        return float(correct[mask].float().mean())

    return dict(voice=fraction(y > 0), parcel=fraction(y >= 5), rejection=fraction(y == 0))


def speaker_loss(z: Tensor, labels: Tensor, voices: Tensor) -> Tensor:
    """Bring different speakers of the same intent together. Unknowns are negatives only."""
    different = voices[:, None] != voices[None, :]
    positive = different & (labels[:, None] == labels[None, :]) & (labels[:, None] != 0)
    valid = positive.any(dim=1)
    if not valid.any():
        return z.sum() * 0
    scores = (z[valid] @ z.T / 0.12).masked_fill(~different[valid], -1e4)
    weights = F.normalize(positive[valid].float(), p=1, dim=1)
    return -(weights * scores.log_softmax(dim=1)).sum(1).mean()


def remix(folder: Path, rows: list[dict], seed: int) -> Tensor:
    """Recompute frame selection after adding fresh interference to training PCM."""
    return clips(folder, "train", rows, seed, train_snr=(-6.0, 16.0))[2]


def train(
    root: Path,
    out: Path,
    epochs: int,
    initial: Path | None = None,
    refresh: bool = False,
    align: bool = False,
) -> None:
    if epochs < 10:
        raise ValueError("Use at least ten epochs")
    torch.manual_seed(862)
    torch.set_num_threads(3)
    rows = json.loads((root / "commands/index.json").read_bytes())
    check_split(rows)
    identity = json.loads((root / "states.json").read_bytes())
    keys = prototypes(torch.tensor(identity["states"]))
    phrases = [r["text"] for r in rows if r["split"] == "train"]
    vocab = {name: i for i, name in enumerate(sorted(set(phrases)))}
    aux = torch.tensor([vocab[name] for name in phrases])
    voices = [r["speaker"] for r in rows if r["split"] == "train"]
    speakers = {name: i for i, name in enumerate(sorted(set(voices)))}
    speaker = torch.tensor([speakers[name] for name in voices])
    out.mkdir(exist_ok=False)
    print(
        json.dumps(
            dict(epoch=0, train=len(aux), validation=sum(r["split"] == "validation" for r in rows))
        ),
        flush=True,
    )
    clean, y, noisy, signal, noise, _ = clips(root / "commands", "train", rows, 8132)
    clear, labels, drone, *_ = clips(root / "commands", "validation", rows, 4311)
    net = load_command(initial, identity["manifestHash"]) if initial else CommandEncoder()
    rate = 0.00055 if initial else 0.003
    head = nn.Linear(896, len(vocab))
    opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=rate, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=rate, total_steps=epochs, pct_start=0.12
    )
    best = -1.0
    for epoch in range(1, epochs + 1):
        if refresh and (epoch - 1) % 4 == 0:
            noisy = remix(root / "commands", rows, 97137 + epoch)
        net.train()
        for idx in torch.randperm(len(y)).split(96):
            if len(idx) < 2:
                continue
            base = torch.where(torch.rand(len(idx), 1, 1) < 0.5, clean[idx], signal[idx])
            x = mixed_power(base, noise[torch.randint(len(y), (len(idx),))])
            x = torch.where(torch.rand(len(idx), 1, 1) < (0.75 if refresh else 0.1), noisy[idx], x)
            if initial:
                varied = vary_channel(x)
                x = torch.where(torch.rand(len(x), 1, 1) < 0.75, varied, x)
            z = net(x)
            loss = F.cross_entropy(TEMPERATURE * z @ keys.T, y[idx], label_smoothing=0.01)
            loss = loss + 0.24 * F.cross_entropy(head(z * 10), aux[idx])
            if align:
                loss = loss + 0.32 * speaker_loss(z, y[idx], speaker[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        a = measure(net, keys, clear, labels)
        b = measure(net, keys, drone, labels)
        stats = dict(
            epoch=epoch, epochs=epochs, clean=a["voice"], noisy=b["voice"], validation=[a, b]
        )
        print(json.dumps(stats), flush=True)
        score = min(quality(**a), quality(**b))
        if score > best:
            torch.save(
                dict(model=net.state_dict(), manifest=identity["manifestHash"], stats=stats),
                out / "command.tmp",
            )
            (out / "command.tmp").replace(out / "command.pt")
            best = score
    if best < 0:
        raise ValueError("Unknown speech rejection failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--initial",
        type=Path,
        help="Continue from matching command weights with channel and tempo augmentation",
    )
    parser.add_argument(
        "--remix",
        action="store_true",
        help="Periodically regenerate noisy PCM features for the training split",
    )
    parser.add_argument(
        "--align",
        action="store_true",
        help="Supervise cross-speaker intent similarity on training voices",
    )
    args = parser.parse_args()
    train(args.root, args.out, args.epochs, args.initial, args.remix, args.align)
