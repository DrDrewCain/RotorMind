"""Fit a permutation-equivariant cost for masked cubemap retrieval."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .match_detail import read_pair
from .panorama_match import FORWARD, RIGHT, UP, edges


def balanced_logits(logits: Tensor, rounds: int = 15) -> Tensor:
    """One bank contains one candidate for each query. No diagonal prior."""
    for _ in range(rounds):
        logits = logits.log_softmax(-1).log_softmax(-2)
    return logits


def reorder_edges(x: Tensor, order: Tensor) -> Tensor:
    """Apply the same orientation change to all paired seams at every scale."""
    bands: Tensor = x.unflatten(-1, (20, 4))
    return bands.index_select(-1, order).flatten(-2)


def bank_loss(z: Tensor) -> Tensor:
    """Train with the same one-to-one competition used to rank complete banks."""
    if z.ndim != 3 or z.size(1) != z.size(2):
        raise ValueError("Expected square panorama banks")
    joint = balanced_logits(z, rounds=6)
    return -joint.diagonal(dim1=-1, dim2=-2).mean()


def seam_features(rgb: Tensor, face: int) -> Tensor:
    """Pool progressively wider bands across both sides of each of four seams."""
    out = []
    pairs = []
    for k in range(3):
        strip = edges(rgb[:, :, k : 64 - k, k : 64 - k].float(), face)
        index = (torch.arange(64) - k).clamp(0, 63 - 2 * k)
        pairs.append(torch.stack(strip)[:, :, :, index])
        if k == 1:
            continue
        bank = torch.stack(pairs).mean(0)
        for scale in (1, 2, 4, 8, 16):
            q, c = bank.reshape(2, 64, 4, -1, scale, 3).mean(4)
            err = (q[:, None] - c[None]).square().mean(-1) * (scale * (k + 1) / 100)
            out.append(err.log1p().mean(-1))
            out.append((err / (1 + err)).mean(-1))
    return torch.cat(out, -1)


def matcher() -> nn.Sequential:
    return nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 1))


def project(image: Tensor) -> Tensor:
    """Equirectangular RGB to the simulator's bottom-up cube faces."""
    if image.ndim != 3 or image.shape[1:] != (image.shape[0] * 2, 3) or image.dtype != torch.uint8:
        raise ValueError("Expected 2:1 RGB panorama")
    axis = (torch.arange(64) + 0.5) / 32 - 1
    rays = (
        FORWARD[:, None, None, :]
        + axis[None, None, :, None] * RIGHT[:, None, None, :]
        + axis[None, :, None, None] * UP[:, None, None, :]
    )
    x, y, z = F.normalize(rays, dim=-1).unbind(-1)
    u = torch.atan2(x, -z) / torch.pi
    v = -2 * y.asin() / torch.pi
    # Bilinear sampling wraps longitude, while the poles clamp.
    w = image.shape[1]
    wrapped = torch.cat([image[:, -1:], image, image[:, :1]], 1)
    grid = torch.stack([u * w / (w + 2), v], -1).reshape(1, -1, 64, 2)
    values = F.grid_sample(
        wrapped.permute(2, 0, 1)[None].float(), grid, align_corners=False, padding_mode="border"
    )
    return values[0].permute(1, 2, 0).reshape(6, 64, 64, 3).round().byte()


def photos(folder: Path) -> tuple[Tensor, dict[str, str]]:
    from PIL import Image

    images = []
    hashes: dict[str, str] = {}
    for p in sorted(folder.glob("*.jpg")):
        with Image.open(p) as image:
            if image.width != image.height * 2 or image.width > 16384:
                raise ValueError("Invalid panorama dimensions")
            image.draft("RGB", (768, 384))
            small = image.convert("RGB").resize((1024, 512), Image.Resampling.LANCZOS)
            cube = project(torch.from_numpy(np.array(small)))
        digest = sha256(cube.numpy().tobytes()).hexdigest()
        if digest in hashes.values():
            raise ValueError("Duplicate panorama")
        images.append(cube)
        hashes[p.name] = digest
    if not images or len(images) % 64:
        raise ValueError("Supply complete banks of 64 panoramas")
    return torch.stack(images), hashes


def load_seam(
    path: Path,
    train: list[str],
    test: list[str],
    *,
    dev: str | None = None,
    hashes: dict[str, str] | None = None,
) -> nn.Sequential:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (
        set(record["training"]) != set(train)
        or record["validation"] in train + test
        or set(train) & set(test)
    ):
        raise ValueError("Panorama split mismatch")
    if (dev is not None and record["validation"] != dev) or (
        hashes is not None and record.get("photos", {}) != hashes
    ):
        raise ValueError("Different panorama training data")
    net = matcher()
    net.load_state_dict(record["model"])
    if not all(t.isfinite().all() for t in net.state_dict().values()):
        raise ValueError("Non-finite panorama weights")
    return net.eval()


def train(
    root: Path, out: Path, epochs: int, extra: Path | None = None, initial: Path | None = None
) -> None:
    if epochs < 1:
        raise ValueError("Positive epoch count required")
    torch.manual_seed(456)
    torch.set_num_threads(2)
    meta = json.loads((root / "detail/matches.json").read_bytes())
    cities = meta["training"]
    dev = meta["validation"]
    if (
        set(cities + [dev]) & set(meta["cities"])
        or dev in cities
        or len(cities) != len(set(cities))
        or any(Path(c).name != c for c in cities + [dev])
    ):
        raise ValueError("Invalid training cities")
    out.mkdir(exist_ok=False)
    banks, hashes = photos(extra) if extra else (torch.empty(0), {})
    print(
        json.dumps(
            dict(epoch=0, train=(len(cities) * 2 + len(banks) // 32) * 384, validation=3 * 384)
        ),
        flush=True,
    )

    def sample(city: str | Tensor, sigma: float) -> Tensor:
        raw = read_pair(root / "views" / (city + ".rgb")) if isinstance(city, str) else city
        rgb = (raw.float() * 0.85 + torch.randn(raw.shape) * sigma).round().clamp(0, 255)
        return torch.stack([seam_features(rgb, f) for f in range(6)])

    x = torch.cat([sample(c, s) for c in cities for s in (5.0, 9.0)])
    v = torch.cat([sample(dev, 9.0) for _ in range(3)])
    if extra:
        x = torch.cat([x, *[sample(bank, s) for bank in banks.split(64) for s in (5.0, 9.0)]])
    if initial:
        net = load_seam(initial, cities, list(meta["cities"]), dev=dev, hashes=hashes).train()
    else:
        net = matcher()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002 if initial else 0.005)
    best = -1.0
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x)).split(4):
            if initial:
                # Randomly exchange the horizontal and vertical axes and their signs.
                order = torch.arange(4).view(2, 2)[torch.randperm(2)][:, torch.randperm(2)]
                loss = bank_loss(net(reorder_edges(x[idx], order.flatten())).squeeze(-1))
            else:
                z = net(x[idx]).squeeze(-1)
                loss = -(z.log_softmax(-1) + z.log_softmax(-2)).diagonal(dim1=-2, dim2=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = balanced_logits(net(v).squeeze(-1))
            rank = (z >= z.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)).sum(-1)
            top1 = float((rank == 1).float().mean())
            top5 = float((rank <= 5).float().mean())
            print(json.dumps(dict(epoch=epoch, epochs=epochs, top1=top1, top5=top5)), flush=True)
            if top1 > best:
                best = top1
                torch.save(
                    dict(
                        model=net.state_dict(),
                        training=cities,
                        photos=hashes,
                        validation=dev,
                        epoch=epoch,
                    ),
                    out / "seam.pt",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--extra", type=Path)
    parser.add_argument(
        "--initial", type=Path, help="Refine a matching checkpoint on balanced banks"
    )
    args = parser.parse_args()
    train(args.root, args.out, args.epochs, args.extra, args.initial)
