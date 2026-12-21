"""Self-hosted low-rank tuning on RotorMind states. No dispatch or network access."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "checkpoints/minimac-web"
WIDTH = 896
SPLITS = ("train", "validation", "test")


def records(path: Path, training: bool) -> list[dict]:
    examples: list[dict] = []
    seen: set[str] = set()
    with path.open(encoding="utf8") as source:
        for i, line in enumerate(source, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {i}")
            value = row.get("input")
            if isinstance(value, str) and 0 < len(value) <= 256 and value.strip():
                key = " ".join(value.casefold().split())
            elif (
                isinstance(value, list)
                and len(value) == WIDTH
                and all(type(v) in (float, int) for v in value)
            ):
                vec = torch.tensor(value, dtype=torch.float32)
                norm = vec.norm()
                if not norm.isfinite() or norm < 1e-8:
                    raise ValueError(f"Invalid latent vector on line {i}")
                key = hashlib.sha256((vec / norm).numpy().tobytes()).hexdigest()
            else:
                raise ValueError(f"Invalid text or latent vector on line {i}")
            if training:
                label = row.get("target")
                if not isinstance(label, str) or not 0 < len(label.strip()) <= 120:
                    raise ValueError(f"Expected a label on line {i}")
                row["target"] = label.strip()
                if row.get("split") not in SPLITS or key in seen:
                    raise ValueError(f"Duplicate input or invalid split on line {i}")
                seen.add(key)
            examples.append(row)
    if not examples:
        raise ValueError("Provide examples")
    return examples


def latents(folder: Path, rows: list[dict], labels: list[str], edge: bool, pin: str | None = None) -> tuple[Tensor, str]:
    texts = [row["input"] for row in rows if isinstance(row["input"], str)] + labels
    manifest = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    if pin is not None and manifest != pin:
        raise ValueError("Core manifest mismatch")
    states = []
    if texts:
        reply = json.loads(
            subprocess.check_output(
                [
                    "node",
                    str(ROOT / "scripts/task_latents.mjs"),
                    str(folder),
                    "edge" if edge or pin else "resident",
                    *([pin] if pin else []),
                ],
                input=json.dumps(texts).encode(),
            )
        )
        if reply["manifestHash"] != manifest:
            raise ValueError("Core manifest mismatch")
        states = reply["states"]
    if len(states) != len(texts):
        raise ValueError("Unexpected number of encoded states")
    remaining = iter(states)
    vectors = [next(remaining) if isinstance(row["input"], str) else row["input"] for row in rows]
    x = torch.tensor(vectors + list(remaining), dtype=torch.float32)
    if (
        x.shape != (len(rows) + len(labels), WIDTH)
        or not x.isfinite().all()
        or x.norm(dim=1).min() < 1e-8
    ):
        raise ValueError("Invalid states")
    return F.normalize(x, dim=1), manifest


class TaskAdapter(nn.Module):
    """Rank-limited residual update to the shared representation."""

    keys: Tensor
    centre: Tensor

    def __init__(self, keys: Tensor, centre: Tensor, rank: int):
        super().__init__()
        self.register_buffer("keys", F.normalize(keys - keys.mean(0), dim=1))
        self.register_buffer("centre", centre)
        self.down = nn.Linear(WIDTH, rank, bias=False)
        self.up = nn.Linear(rank, WIDTH, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        z = x - self.centre
        return 12 * F.normalize(z + self.up(self.down(z)), dim=1) @ self.keys.T


def fit(
    rows: list[dict], x: Tensor, labels: list[str], rank: int, epochs: int
) -> tuple[TaskAdapter, dict]:
    if not 1 <= rank <= 128 or not 1 <= epochs <= 1000 or len(labels) < 2:
        raise ValueError("Require at least two labels, rank 1–128, epochs 1–1000")
    features, keys = x[: len(rows)], x[len(rows) :]
    if torch.unique(features, dim=0).shape[0] != len(rows):
        raise ValueError("Duplicate encoded input")
    if torch.unique(keys, dim=0).shape[0] != len(labels):
        raise ValueError("Labels must have distinct encodings")
    group = {s: torch.tensor([r["split"] == s for r in rows]) for s in SPLITS}
    for name, mask in group.items():
        if not mask.any() or {r["target"] for r in rows if r["split"] == name} != set(labels):
            raise ValueError(f"Each split must cover every label, check {name}")
    y = torch.tensor([labels.index(r["target"]) for r in rows])
    train, valid = group["train"], group["validation"]
    model = TaskAdapter(keys, features[train].mean(0), rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    print(
        json.dumps(
            dict(epoch=0, train=int(train.sum()), validation=int(valid.sum()), epochs=epochs)
        ),
        flush=True,
    )
    best = float("inf")
    initial = model(features).detach()
    chosen = 0
    weights = {}
    for epoch in range(1, epochs + 1):
        ids = train.nonzero().flatten()
        for batch in ids[torch.randperm(len(ids))].split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(features[batch]), y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            pred = model(features[valid])
            cross_entropy = float(F.cross_entropy(pred, y[valid]))
            accuracy = float((pred.argmax(1) == y[valid]).float().mean())
            if cross_entropy < best:
                chosen, best = epoch, cross_entropy
                weights = {key: v.detach().clone() for key, v in model.state_dict().items()}
            print(
                json.dumps(
                    dict(
                        epoch=epoch,
                        epochs=epochs,
                        accuracy=accuracy,
                        train_accuracy=float(
                            (model(features[train]).argmax(1) == y[train]).float().mean()
                        ),
                    )
                ),
                flush=True,
            )
    model.load_state_dict(weights)
    test = group["test"]
    after = model(features[test]).argmax(1)
    before = initial[test].argmax(1)
    return model, dict(
        selected=chosen,
        before=float((before == y[test]).float().mean()),
        after=float((after == y[test]).float().mean()),
        n=int(test.sum()),
        confusion=torch.bincount(len(labels) * y[test] + after, minlength=len(labels) ** 2)
        .view(len(labels), len(labels))
        .tolist(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "predict"])
    parser.add_argument("examples", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--manifest-sha256", help="Expected manifest digest for a custom Q8 package")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--edge", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(811)
    rows = records(args.examples, args.mode == "train")
    if args.mode == "train":
        if args.adapter.exists():
            raise FileExistsError("Use a new adapter folder")
        labels = sorted({r["target"] for r in rows})
        x, manifest = latents(args.model, rows, labels, args.edge, args.manifest_sha256)
        model, report = fit(rows, x, labels, args.rank, args.epochs)
        args.adapter.mkdir(parents=True, mode=0o700)
        path = args.adapter / "task.pt"
        torch.save(model.state_dict(), path)
        info = dict(
            format=1,
            manifest=manifest,
            rank=args.rank,
            labels=labels,
            test=report,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        (args.adapter / "task.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report))
        return
    info = json.loads((args.adapter / "task.json").read_text())
    path = args.adapter / "task.pt"
    if (
        info["format"] != 1
        or not 1 <= info["rank"] <= 128
        or hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]
    ):
        raise ValueError("Invalid adapter")
    x, manifest = latents(args.model, rows, [], args.edge, args.manifest_sha256)
    if info["manifest"] != manifest:
        raise ValueError("Adapter requires its original MoE checkpoint")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    labels = info["labels"]
    if (
        not isinstance(labels, list)
        or len(labels) < 2
        or not all(isinstance(label, str) and label.strip() for label in labels)
        or len(set(labels)) != len(labels)
        or saved["keys"].shape != (len(labels), WIDTH)
        or saved["centre"].shape != (WIDTH,)
        or not all(t.isfinite().all() for t in saved.values())
    ):
        raise ValueError("Invalid adapter labels or weights")
    model = TaskAdapter(saved["keys"], saved["centre"], info["rank"])
    model.load_state_dict(saved)
    with torch.no_grad():
        for scores in model(x).softmax(-1):
            print(
                json.dumps(
                    dict(label=info["labels"][int(scores.argmax())], score=float(scores.max())),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    main()
