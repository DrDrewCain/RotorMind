"""Transfer the recorded stop encoder to English MSWC word clips.

These are aligned excerpts of human speech, not operator commands. Do not join
words into artificial utterances or use word recognition as flight authority.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .stop_expert import network, normalize
from .recorded_words import digest
from src.speech.command_encoder import sample_frames, spectrum

WORDS = "stop resume survey fly home find red blue green yellow purple orange parcel pause land start return".split()
REVISION = "0bc9df68e92fd6bb54176bf7eb29e2b9e97cb218"
INDEX_HASH = "11c773dc47fece8993693798414f04475e19d596671e1742a3dd040e66d6cbce"


SELECTION = "1286977e077031bc0184808cd89736ab2b8bad240f0921fb03b34b7554b34c70"


def provenance(rows: list[dict]) -> str:
    keys = sorted((r["key"], r["sha256"], r["word"], r["speaker"], r["fold"]) for r in rows)
    return sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def disjoint(rows: list[dict]) -> dict[str, list[dict]]:
    """Keep the held-out speaker assignment, drop overlap in earlier folds."""
    seen: set[str] = set()
    groups: dict[str, list[dict]] = {}
    repeats = Counter(r["sha256"] for r in rows)
    for fold in ("test", "dev", "train"):
        selected = []
        for r in rows:
            if r["fold"] != fold or r["speaker"] in seen or repeats[r["sha256"]] != 1:
                continue
            if (
                not r["speaker"]
                or r["word"] not in WORDS
                or not re.fullmatch("[0-9a-f]{64}", r["sha256"])
            ):
                raise ValueError("Invalid recording metadata")
            selected.append(r)
        groups[fold] = selected
        seen.update(r["speaker"] for r in selected)
    return groups


def waveform(path: Path, expected: str) -> Tensor:
    import soundfile as sf
    from scipy.signal import resample_poly

    raw = path.read_bytes()
    if len(raw) > 100000 or sha256(raw).hexdigest() != expected:
        raise ValueError("Changed audio")
    with sf.SoundFile(io.BytesIO(raw)) as audio:
        if audio.samplerate != 48000 or audio.channels != 1 or not 2000 <= len(audio) <= 96000:
            raise ValueError("Expected mono 48 kHz Opus")
        x = audio.read(dtype="float32")
    return torch.from_numpy(np.ascontiguousarray(resample_poly(x, 1, 3)))


def decode(path: Path, expected: str) -> Tensor:
    power = spectrum(waveform(path, expected))
    return power[sample_frames(power)]


def prepare(folder: Path, out: Path) -> None:
    torch.set_num_threads(1)
    if digest(folder / "splits.tar.gz") != INDEX_HASH:
        raise ValueError("Unexpected MSWC index")
    files = folder / "spoken"
    rows = [r for p in sorted(files.glob("*.json")) for r in json.loads(p.read_bytes())]
    if provenance(rows) != SELECTION:
        raise ValueError("Changed word labels, speaker splits or audio hashes")
    groups = disjoint(rows)
    out.mkdir(exist_ok=False)
    info: dict[str, dict] = {}
    for fold in ("train", "dev", "test"):
        items = groups[fold]
        counts = Counter(r["word"] for r in items)
        if set(counts) != set(WORDS):
            raise ValueError("Word missing from fold")
        (out / (fold + ".json")).write_text(json.dumps(items))
        p = out / (fold + ".pt")
        x = torch.stack([decode(files / (r["sha256"] + ".opus"), r["sha256"]) for r in items])
        y = torch.tensor([WORDS.index(r["word"]) for r in items])
        torch.save((x, y), p)
        info[fold] = dict(
            hash=digest(p), n=len(y), speakers=len({r["speaker"] for r in items}), words=counts
        )
        print(fold, info[fold], flush=True)
    (out / "source.json").write_text(
        json.dumps(
            dict(revision=REVISION, folds=info, excluded=len(rows) - sum(map(len, groups.values())))
        )
    )


def load(folder: Path, split: str) -> tuple[Tensor, Tensor]:
    if split not in {"train", "dev", "test"}:
        raise ValueError("Invalid split")
    info = json.loads((folder / "source.json").read_bytes())
    path = folder / (split + ".pt")
    if info["revision"] != REVISION or digest(path) != info["folds"][split]["hash"]:
        raise ValueError("Bad MSWC split")
    x, y = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return x, y


def evaluate(z: Tensor, y: Tensor) -> dict:
    if not z.isfinite().all() or z.shape != (len(y), len(WORDS)):
        raise ValueError("Incomplete scores")
    prob, pred = z.softmax(1).max(1)
    cm = torch.bincount(len(WORDS) * y + pred, minlength=len(WORDS) ** 2).reshape(len(WORDS), -1)
    support = cm.sum(1)
    if int(support.min()) == 0:
        raise ValueError("Unobserved class")
    return dict(
        top1=float((pred == y).float().mean()),
        macro=float((cm.diag() / support).mean()),
        accepted=int(((prob >= 0.80) & (pred == y)).sum()),
        incorrect_accepted=int(((prob >= 0.80) & (pred != y)).sum()),
        count=len(y),
        words=WORDS,
        confusion=cm.tolist(),
    )


def train(
    folder: Path, initial: Path, out: Path, epochs: int, device: str = "cpu", seed: int = 5522
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net = network()
    state = torch.load(initial, weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"])
    net[-1] = nn.Linear(320, len(WORDS))
    x, y = load(folder, "train")
    vx, vy = load(folder, "dev")
    print(json.dumps(dict(epoch=0, train=len(y), validation=len(vy))), flush=True)
    out.mkdir(exist_ok=False)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007)
    policy = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0014, total_steps=epochs * ((len(y) + 127) // 128)
    )
    weight = torch.bincount(y).float().rsqrt().to(device)
    best = -1.0
    for epoch in range(1, epochs + 1):
        net.train()
        for indices in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            logits = net(normalize(x[indices].to(device)))
            F.cross_entropy(logits, y[indices].to(device), weight=weight).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            policy.step()
        with torch.no_grad():
            metrics = evaluate(
                torch.cat(
                    [net.eval()(normalize(chunk.to(device))).cpu() for chunk in vx.split(128)]
                ),
                vy,
            )
        print(
            json.dumps(
                dict(epoch=epoch, epochs=epochs, top1=metrics["top1"], macro=metrics["macro"])
            ),
            flush=True,
        )
        score = metrics["top1"] + metrics["macro"]
        if score > best:
            best = score
            torch.save(
                dict(
                    model={k: v.cpu() for k, v in net.state_dict().items()},
                    epoch=epoch,
                    seed=seed,
                    dev=metrics,
                    source=digest(folder / "source.json"),
                    parent=digest(initial),
                ),
                out / "lexicon.tmp",
            )
            (out / "lexicon.tmp").replace(out / "lexicon.pt")


@torch.no_grad()
def compare(folder: Path, models: list[Path], split: str) -> dict:
    """Equal logit weights, unchanged confidence threshold and shared input tensors."""
    if not models or split not in {"test", "dev"}:
        raise ValueError("Expected checkpoints and an evaluation split")
    hashes = [digest(p) for p in models]
    if len(set(hashes)) != len(models):
        raise ValueError("Repeated word expert")
    torch.set_num_threads(2)
    x, y = load(folder, split)
    predictions = []
    for model in models:
        state = torch.load(model, weights_only=True, map_location="cpu")
        if state["source"] != digest(folder / "source.json"):
            raise ValueError("Mismatched MSWC baseline")
        net = network()
        net[-1] = nn.Linear(320, len(WORDS))
        net.load_state_dict(state["model"])
        predictions.append(torch.cat([net.eval()(normalize(chunk)) for chunk in x.split(128)]))
    return dict(evaluate(torch.stack(predictions).mean(0), y), split=split, hashes=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "train", "dev", "test"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=5522)
    parser.add_argument("--also", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.folder, args.out)
    elif not args.checkpoint:
        parser.error("Pass --checkpoint")
    elif args.mode == "train":
        train(args.folder, args.checkpoint, args.out, args.epochs, args.device, args.seed)
    else:
        scores = compare(args.folder, [args.checkpoint, *args.also], args.mode)
        with args.out.open("x") as stream:
            json.dump(scores, stream)
