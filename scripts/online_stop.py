"""Research replay only. No microphone, controller input, or persisted speaker weights.

Fit a linear readout on intermediate speech features. Start fresh per held-out
speaker and assume a correct label arrives immediately after each utterance.
Measure against the identical readout with no feedback on the same stream.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .guided_speech import samples
from .real_voice_eval import audit, decisions
from .recorded_words import digest
from .stop_expert import STOP, network, normalize

# Chosen by leaving out each of 19 development speakers. This is a signed
# least-squares score, not a calibrated probability or the controller confidence.
RIDGE = 0.05
BOUNDARY = -0.55 + math.log(4) / 9


class RecursiveStop:
    """Recursive least squares, updating only after the label arrives."""

    def __init__(self, x: Tensor, y: Tensor):
        if (
            x.ndim != 2
            or not x.isfinite().all()
            or y.shape != (len(x),)
            or set(y.tolist()) != {0, 1}
        ):
            raise ValueError("Need finite observations of stop and other commands")
        a = x.double()
        self.inverse = torch.cholesky_inverse(
            torch.linalg.cholesky(a.T @ a + RIDGE * torch.eye(a.size(1), dtype=a.dtype))
        )
        self.weights = self.inverse @ (a.T @ (2 * y.double() - 1))
        self.pending: Tensor | None = None

    def issue(self, x: Tensor) -> float:
        if self.pending is not None or x.shape != self.weights.shape or not x.isfinite().all():
            raise ValueError("Invalid observation or still awaiting a label")
        self.pending = x.detach().double().clone()
        return float(self.weights @ self.pending)

    def observe(self, y: int) -> None:
        if y not in (0, 1) or self.pending is None:
            raise ValueError("Missing prediction or invalid feedback")
        x = self.pending
        v = self.inverse @ x
        gain = v / (1 + x @ v)
        self.weights += gain * (2 * y - 1 - self.weights @ x)
        self.inverse -= torch.outer(gain, v)
        self.pending = None


def features(net: nn.Sequential, x: Tensor) -> Tensor:
    a = normalize(x)
    stages = []
    for i, layer in enumerate(net):
        a = layer(a)
        if i in (7, 15, 23):
            stages.append(F.normalize(torch.cat([a.mean(-1), a.amax(-1)], 1)))
        if i == 23:
            break
    z = torch.cat(stages, 1) / math.sqrt(3)
    return F.pad(z.double(), (0, 1), value=math.sqrt(0.5))


@torch.no_grad()
def run(folder: Path, english: Path, checkpoint: Path, out: Path) -> dict:
    torch.set_num_threads(1)
    audit(english)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["source"] != digest(english / "source.json"):
        raise ValueError("Wrong speech source")
    net = network().eval()
    net.load_state_dict(state["model"])
    ((base, labels), (x, y)), (_, order), inventory = samples(folder, english)
    if len(set(order)) != len(order):
        raise ValueError("Repeated utterance")
    speakers = sorted({key[0] for key in order})
    out.mkdir(exist_ok=False)
    print(json.dumps(dict(epoch=0, train=len(base), validation=len(x))), flush=True)
    z = torch.cat([features(net, part) for part in base.split(64)])
    cold = []
    online = []
    truth = []
    with (out / "events.jsonl").open("x") as log:
        for n, speaker in enumerate(speakers, 1):
            model = RecursiveStop(z, labels)
            initial = model.weights.clone()
            indices = sorted(
                (i for i, k in enumerate(order) if k[0] == speaker), key=order.__getitem__
            )
            for t, i in enumerate(indices, 1):
                observation = features(net, x[i : i + 1])[0]
                cold.append(float(initial @ observation) >= BOUNDARY)
                online.append(model.issue(observation) >= BOUNDARY)
                label = int(y[i])
                truth.append(STOP * label)
                log.write(
                    json.dumps(
                        dict(stream=n, t=t, cold=cold[-1], online=online[-1], stop=bool(label))
                    )
                    + "\n"
                )
                model.observe(label)
            log.flush()
            if 0 in truth and STOP in truth:
                stats = decisions(torch.tensor(online), torch.tensor(truth))
                print(
                    json.dumps(
                        dict(
                            epoch=n,
                            epochs=len(speakers),
                            recall=stats["stop"][0] / stats["stop"][1],
                            rejection=stats["rejection"][0] / stats["rejection"][1],
                        )
                    ),
                    flush=True,
                )
    report = dict(
        scope="VoiceStick isolated stop and single-direction negatives only",
        min_recall=0.90,
        min_rejection=0.99,
        inventory=inventory,
        score_threshold=BOUNDARY,
        ridge=RIDGE,
        checkpoint=digest(checkpoint),
        feedback="one true label per prediction, speaker reset",
        frozen=decisions(torch.tensor(cold), torch.tensor(truth)),
        prequential=decisions(torch.tensor(online), torch.tensor(truth)),
        full_commands_verified=False,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "english", "checkpoint", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(args.folder, args.english, args.checkpoint, args.out)
