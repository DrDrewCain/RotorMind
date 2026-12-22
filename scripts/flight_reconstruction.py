"""Audit the same 448 outcome times with progressively later observations.

Only the first row forecasts a full second ahead. The inertial reconstruction
uses reference attitude and a velocity bias correction from prior intervals.
It explains recorded motion and can never satisfy the flight readiness gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
from torch import Tensor

from .flight_competition import SPEC
from .inertial_replay import HZ, audit
from .inertial_stream import Windows, euroc_imu, physical
from .instrument_motion import Forecast, encode
from .recorded_eval import TEST, TRAIN
from .recorded_words import digest
from .tilt_flight import calibrate
from .tilt_trial import euroc
from .train_flight import directions
from .trajectory_memory import load_inputs
from .turn_trial import save

STEPS = (0, 50, 100, 150)


def impulse_curve(x: Tensor) -> Tensor:
    """Integrate world acceleration, correcting only from complete prior seconds."""
    if x.ndim != 2 or x.shape[1] != 12 or len(x) <= 2 * HZ or not x.isfinite().all():
        raise ValueError("Expected complete finite physical samples")
    v = x[::HZ, :3]
    n = len(v) - 1
    impulse = x[1 : n * HZ + 1, 9:12].reshape(n, HZ, 3).cumsum(1) / HZ
    error = impulse[:-1, -1] - v[:-1].diff(dim=0)
    bias = error.cumsum(0) / torch.arange(1, n)[:, None]
    delta = impulse[1:, 49::50] - bias[:, None] * torch.arange(1, 5)[None, :, None] / 4
    return torch.cat([v[1:-1, None], v[1:-1, None] + delta], 1)


def observed(x: Tensor, elapsed: int) -> Windows:
    if elapsed not in STEPS or x.shape[1:] != (12,) or len(x) <= 2 * HZ:
        raise ValueError("Expected a complete 200 Hz series and a valid issue offset")
    now = torch.arange(2 * HZ, len(x), HZ) - HZ + elapsed
    series = x[now[:, None] + torch.arange(-HZ, 1, 10), :6]
    blocks = x[now[:, None] + torch.arange(1 - HZ, 1), 6:12].reshape(-1, 20, 10, 6)
    return Windows(
        series, torch.cat([blocks.mean(2), blocks.std(2, unbiased=False)], 2), torch.empty(0)
    )


def counts(pred: Tensor, truth: Tensor, late: Tensor) -> dict:
    hit = pred == truth
    return dict(
        correct=int(hit.sum()), late=int(hit[late].sum()), climbs=int(hit[truth == 3].sum())
    )


@torch.no_grad()
def run(root: Path, rotor: Path, previous: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = json.loads(SPEC.read_bytes())
    trace = previous / "euroc-rotor.jsonl"
    if digest(rotor) != policy["rotor"] or digest(previous / "results.json") != policy["previous"]:
        raise ValueError("Changed benchmark")
    if (
        digest(trace)
        != json.loads((previous / "results.json").read_bytes())["results"]["euroc"]["rotor"][
            "trace"
        ]
    ):
        raise ValueError("Changed reference predictions")
    reference = list(map(json.loads, trace.read_bytes().splitlines()))
    audit(root / "euroc", root / "external/eth-imu")
    tracks = euroc(root, TRAIN + TEST)
    axis = calibrate([(tracks[k].velocity, tracks[k].attitude) for k in TRAIN])
    net, _ = load_inputs(root)
    model = Forecast("rotor").eval()
    model.load_state_dict(torch.load(rotor, weights_only=True, map_location="cpu"))
    rows: list[dict] = []
    for k in TEST:
        track = tracks[k]
        x = physical(track.velocity, track.attitude, euroc_imu(root, k), axis)
        v = impulse_curve(x)
        truth = x[2 * HZ :: HZ, :3]
        recon = directions(v.flatten(0, 1)).reshape(-1, 5)
        predicted = []
        for idx, elapsed in enumerate(STEPS):
            signals = encode(observed(x, elapsed), net)
            predicted.append(model(signals).logits[:, 3 - idx].argmax(1))
        forecasts = torch.stack(predicted, 1)
        for i, y in enumerate(directions(truth).tolist()):
            row = reference[len(rows)]
            if (k, i, y, int(forecasts[i, 0]), int(recon[i, 0])) != (
                row["file"],
                row["t"],
                row["actual"],
                row["fixed"],
                row["now"],
            ):
                raise ValueError("Anchor or full-lead forecast changed")
            rows.append(
                dict(
                    file=k,
                    t=i,
                    actual=y,
                    first=row["first"],
                    forecasts=forecasts[i].tolist(),
                    reconstructed=recon[i].tolist(),
                    error=(v[i] - truth[i]).norm(dim=1).tolist(),
                )
            )
    if len(rows) != len(reference) or len(rows) != 448:
        raise ValueError("Missing decisions")
    late = torch.tensor([r["first"] > 10 for r in rows])
    target = torch.tensor([r["actual"] for r in rows])
    metrics = []
    for i in range(5):
        a = torch.tensor([r["reconstructed"][i] for r in rows])
        p = torch.tensor([r["forecasts"][i] for r in rows]) if i < 4 else None
        metrics.append(
            dict(
                leadMs=1000 - 250 * i,
                reconstruction=counts(a, target, late),
                velocityMAE=sum(r["error"][i] for r in rows) / len(rows),
                forecast=counts(p, target, late) if p is not None else None,
            )
        )
    save(out, "anchors", dict(rows=rows))
    save(
        out,
        "results",
        dict(
            diagnostic=True,
            eligible=False,
            n=len(rows),
            late=int(late.sum()),
            climbs=int((target == 3).sum()),
            trace=digest(out / "anchors.json"),
            measurements=metrics,
        ),
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "rotor", "previous", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.rotor, args.previous, args.out)
