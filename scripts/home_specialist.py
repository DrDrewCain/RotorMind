"""Train only a home expert against human recordings, preserving the other speech heads."""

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

from src.speech.command_encoder import TEMPERATURE
from .endpoint_voice import INTENT_TENSOR_SHA256, Bank, evaluate, metrics, predict, stream
from .home_acoustics import ACOUSTICS, WIDTH
from .recorded_words import digest
from .voice_transfer import Projection
from .world_adapter import fingerprint


def read(folder: Path, name: str) -> tuple[Bank, Tensor]:
    path = folder / (name + ".pt")
    if digest(path) != json.loads((folder / "hashes.json").read_bytes())[name]:
        raise ValueError("Unexpected acoustic data")
    data = torch.load(path, weights_only=True, map_location="cpu")
    fine = data.pop("fine")
    b = Bank(**data)
    if b.x.shape[1] != WIDTH or fine.shape != b.y.shape or (fine < -1).any() or (fine > 10).any():
        raise ValueError("Unexpected fine labels")
    return b, fine


def fit(folder: Path, keys: Tensor) -> tuple[Projection, dict]:
    torch.manual_seed(718)
    train = [read(folder, k + "-train") for k in ("home", "robot")]
    dev = [read(folder, k + "-dev")[0] for k in ("home", "robot")]
    x = torch.cat([b.pooled() for b, _ in train])
    y = torch.cat([b.y for b, _ in train])
    fine = torch.cat([t for _, t in train])
    if not torch.equal(y == 3, (fine == 6) | ((fine == -1) & (y == 3))) or set(y.tolist()) != {
        0,
        3,
    }:
        raise ValueError("Expected home labels")
    ids = torch.arange(len(y)).repeat_interleave(1 + 4 * (y == 3).long())
    net = Projection(WIDTH)
    net.fit_statistics(x)
    auxiliary = nn.Linear(896, 11)
    params = list(net.parameters()) + list(auxiliary.parameters())
    opt = torch.optim.AdamW(params, lr=0.0015, weight_decay=0.02)
    print(
        json.dumps(dict(epoch=0, train=len(y), validation=sum(len(b.y) for b in dev))), flush=True
    )
    best = -1.0
    for epoch in range(1, 25):
        net.train()
        for i in ids[torch.randperm(len(ids))].split(64):
            z = net(x[i])
            loss = F.cross_entropy(TEMPERATURE * z @ keys.T, y[i])
            mask = fine[i] >= 0
            if mask.any():
                loss = loss + F.cross_entropy(20 * auxiliary(z[mask]), fine[i][mask])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        scores = [metrics(b.y, predict(net, keys, b)) for b in dev]
        recall = mean(r["home"][0] / r["home"][1] for r in scores)
        rejection = mean(r["unknown"][0] / r["unknown"][1] for r in scores)
        row = dict(epoch=epoch, epochs=24, recall=recall, rejection=rejection, dev=scores)
        print(json.dumps(row), flush=True)
        if recall + rejection > best:
            best, selected, state = recall + rejection, row, deepcopy(net.state_dict())
    net.load_state_dict(state)
    return net.eval(), selected


def run(folder: Path, parent: Path, out: Path) -> None:
    torch.set_num_threads(2)
    keys = torch.load(parent, map_location="cpu", weights_only=True)["keys"]
    if (
        keys.shape != (11, 896)
        or sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
    ):
        raise ValueError("Expected original step 680 speech keys")
    out.mkdir(exist_ok=False)
    net, selected = fit(folder, keys)
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)
    model_hash = fingerprint(net)
    torch.save(
        dict(model=net.state_dict(), keys=keys, digest=model_hash, selected=selected),
        out / "projection.pt",
    )
    scores = {}
    for name in ("home-exam", "factory", "assistant-guided", "assistant-live", "robot-test"):
        b = read(folder, name)[0]
        pred = predict(net, keys, b)
        scores[name] = evaluate(b, pred)
        if name == "robot-test":
            # In this binary expert, every unrelated command is a negative, including stop.
            # Keep original labels when computing intent scores and reporting false activations.
            binary = Bank(b.x, torch.where(b.y == 3, 3, 0), b.counts, b.lengths, b.meta)
            events = []
            with (out / "replay.jsonl").open("x") as f:
                for event in stream(net, keys, binary, home_only=True):
                    events.append(event)
                    f.write(json.dumps(event) + "\n")
                    f.flush()
            if [r["fixed"] for r in events] != pred.tolist() or fingerprint(net) != model_hash:
                raise ValueError("Changed control")
            scores["robot-adaptive"] = evaluate(b, torch.tensor([r["adaptive"] for r in events]))
    result = dict(
        encoder=ACOUSTICS,
        projection=model_hash,
        selected=selected,
        scores=scores,
        keys=INTENT_TENSOR_SHA256,
        updates=sum(e["changed"] for e in events),
        decisions_changed=sum(e["fixed"] != e["adaptive"] for e in events),
        scope="Home only. Stop intents are out of scope and cannot earn recall credit.",
        deployed=False,
        full_commands_verified=False,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("banks", "parent", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.banks, args.parent, args.output)
