"""Research-only acoustic context veto. Uses human supervision and no text decoder.

The isolated-word projection, context classifier and original head share acoustic
features. Distinguishing corpora can be easier than detecting an additional word,
so independent cross-corpus trials are required before relying on the veto.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import TEMPERATURE, THRESHOLD
from .endpoint_voice import INTENT_TENSOR_SHA256, Bank, metrics, predict, read
from .media_requests import training_data
from .recorded_words import digest
from .voice_transfer import Projection


class Context(nn.Module):
    centre: Tensor
    scale: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("centre", torch.zeros(2048))
        self.register_buffer("scale", torch.ones(2048))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(2048, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2)
        )

    def forward(self, x: Tensor) -> Tensor:
        logits: Tensor = self.classifier(((x - self.centre) / self.scale).clamp(-8, 8))
        return logits


def route(
    primary: Tensor, extra: Tensor, standalone: Tensor, counts: Tensor
) -> tuple[Tensor, Tensor]:
    if (
        primary.ndim != 1
        or extra.shape != primary.shape
        or primary.dtype != torch.long
        or extra.dtype != torch.long
        or ((primary < 0) | (primary > 10)).any()
        or standalone.shape != primary.shape
        or not standalone.isfinite().all()
        or ((standalone < 0) | (standalone > 1)).any()
        or counts.shape != primary.shape
        or counts.dtype != torch.long
        or (counts <= 0).any()
    ):
        raise ValueError("Invalid utterance decisions")
    eligible = torch.tensor([1, 2, 4], device=primary.device)
    isolated = (standalone >= THRESHOLD) & (counts == 1)
    veto = primary.masked_fill(torch.isin(primary, eligible) & ~isolated, 0)
    recover = (primary == 0) & isolated & torch.isin(extra, eligible)
    return veto, torch.where(recover, extra, veto)


def fit_context(single: Tensor, requests: Tensor, dev: list[Bank]) -> Context:
    torch.manual_seed(1309)
    net = Context()
    x = torch.cat([single, requests])
    y = (torch.arange(len(x)) < len(single)).long()
    net.centre.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(1e-4))
    ids = torch.arange(len(y)).repeat_interleave(10 - 9 * y)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for epoch in range(1, 11):
        net.train()
        for i in ids[torch.randperm(len(ids))].split(128):
            opt.zero_grad()
            F.cross_entropy(net(x[i]), y[i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            single_pass = (net(dev[0].pooled()).softmax(1)[:, 1] >= THRESHOLD).float()
            rejected = (net(dev[1].pooled()).softmax(1)[:, 1] < THRESHOLD).float()
        print(json.dumps(dict(epoch=epoch, epochs=34, phase="context",
                              recall=float(single_pass.mean()), rejection=float(rejected.mean()))), flush=True)
    return net


def word_scores(net: Projection, keys: Tensor, dev: list[Bank]) -> tuple[float, float]:
    scores = [metrics(b.y, predict(net, keys, b)) for b in dev]

    def rate(key: str) -> float:
        return float(mean(m[key][0] / m[key][1] for m in scores if key in m))

    return mean(rate(k) for k in ("stop", "resume", "survey")), rate("unknown")


def fit_words(x: Tensor, y: Tensor, dev: list[Bank], keys: Tensor) -> tuple[Projection, int]:
    torch.manual_seed(714)
    net = Projection()
    net.fit_statistics(x)
    ids = torch.arange(len(y)).repeat_interleave(torch.tensor([1, 2, 12, 0, 12])[y])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    best = -1.0
    for epoch in range(1, 25):
        net.train()
        for i in ids[torch.randperm(len(ids))].split(128):
            opt.zero_grad()
            F.cross_entropy(TEMPERATURE * net(x[i]) @ keys.T, y[i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        a, b = word_scores(net, keys, dev)
        print(json.dumps(dict(epoch=epoch + 10, epochs=34, phase="words",
                              recall=a, rejection=b)), flush=True)
        if a + b > best:
            best, state, selected = a + b, deepcopy(net.state_dict()), epoch
    net.load_state_dict(state)
    return net.eval(), selected


@torch.no_grad()
def evaluate(base: Projection, word: Projection, context: Context, keys: Tensor, b: Bank) -> dict:
    primary, extra = (predict(m, keys, b) for m in (base, word))
    standalone = context(b.pooled()).softmax(1)[:, 1]
    veto, combined = route(primary, extra, standalone, b.counts)
    return {
        name: metrics(b.y, pred)
        for name, pred in (("before", primary), ("veto", veto), ("combined", combined))
    }


def run(root: Path, out: Path, *, paired: bool = False) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    original = root / "endpoint-run/projection.pt"
    data = torch.load(original, map_location="cpu", weights_only=True)
    keys = data["keys"]
    if sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256:
        raise ValueError("Wrong latent keys")
    base = Projection().eval()
    base.load_state_dict(data["model"])
    folder = root / "end-01"
    train = [read(folder, k) for k in ("words-train", "google-train")]
    dev = [read(folder, k) for k in ("words-dev", "google-validation")]
    x = torch.cat([b.pooled() for b in train])
    y = torch.cat([b.y for b in train])
    extra = root / "media-input.pt"
    requests, _ = training_data(extra)
    details = None
    if paired:
        from .paired_speech import prepare

        pairs = prepare(root, "mps" if torch.backends.mps.is_available() else "cpu")
        details = pairs["details"]
        print(json.dumps(dict(pairs=details)), flush=True)
        x = torch.cat([x, pairs["singles"]])
        y = torch.cat([y, pairs["y"]])
        requests = torch.cat([requests, pairs["context"]])
    print(json.dumps(dict(epoch=0, train=len(x) + len(requests), validation=sum(len(b.y) for b in dev))), flush=True)
    context = fit_context(x, requests, [dev[0], read(folder, "robot-dev")])
    word, epoch = fit_words(x, y, dev, keys)
    print(json.dumps(dict(selected=epoch)), flush=True)
    path = out / "context.pt"
    torch.save(dict(word=word.state_dict(), context=context.state_dict()), path)
    scores = {}
    for name in ("words-test", "google-test", "assistant-guided", "assistant-live", "robot-test", "home-exam", "factory"):
        scores[name] = evaluate(base, word, context, keys, read(folder, name))
    result = dict(scores=scores, selected=epoch, model=digest(path), parent=digest(original),
                  media=digest(extra), pairs=details, deployed=False, full_commands_verified=False)
    (out / "results.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output, paired=args.paired)
