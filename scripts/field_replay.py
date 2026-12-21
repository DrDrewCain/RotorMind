"""Replay all 24 GrapeSLAM telemetry segments from doi:10.5281/zenodo.14658376.

Wang et al., CC BY 4.0. Use only measured velocity, converted to m/s, and
elapsed time for sampling. No GPS coordinates, route or RC commands.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor

from . import flight_history
from .diagnose_recorded import summary
from .live_motion import Learner
from .recorded_eval import load_predictor
from .train_flight import ACTIONS, directions

BANK = "c9913b20c84786ca7ece78bebe989d7d03f086014ea855699606554e981b5686"


def verify(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("*.xlsx"))
    if len(paths) != 24 or any(p.stat().st_size > 2_000_000 for p in paths):
        raise ValueError("Expected complete GrapeSLAM workbooks")
    content = b"".join(p.name.encode() + sha256(p.read_bytes()).digest() for p in paths)
    if sha256(content).hexdigest() != BANK:
        raise ValueError("Changed flight workbook")
    return paths


def measurements(path: Path) -> Tensor:
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].iter_rows(values_only=True)
        fields = [str(s).strip() for s in next(rows)]
        keys = ["time(millisecond)", "xSpeed(mph)", "ySpeed(mph)", "zSpeed(mph)"]
        ids = [fields.index(k) for k in keys]
        return torch.tensor(
            [[r[i] for i in ids] for r in rows if any(r[i] is not None for i in ids)],
            dtype=torch.float64,
        )
    finally:
        book.close()


def segments(samples: Tensor) -> Iterator[Tensor]:
    if samples.ndim != 2 or samples.shape[1] != 4 or not samples.isfinite().all():
        raise ValueError("Expected complete time and speed samples")
    dt = samples[:, 0].diff()
    if (dt <= 0).any() or (dt % 100 != 0).any():
        raise ValueError("Invalid 10 Hz clock")
    # The log uses NED in mph. The simulator uses east, up, south in m/s.
    velocity = samples[:, [2, 3, 1]] * samples.new_tensor([1, -1, -1]) * 0.44704
    for block in torch.tensor_split(velocity, torch.where(dt != 100)[0] + 1):
        if len(block) < 21:
            continue
        t = torch.arange(0, len(block), 10)
        # Right-endpoint integration, no lookahead. At 10 Hz the latest
        # observation at least 150 ms old is the one 200 ms ago.
        position = (block.cumsum(0) - block[0]) / 10
        yield torch.cat([position[t], block[t], block[(t - 2).clamp_min(0)]], dim=1).float()


def metrics(events: list[dict], key: str) -> dict:
    def labels(k: str) -> Tensor:
        return torch.tensor([ACTIONS.index(e[k]) for e in events])

    return summary(labels("actual"), labels("persistence"), labels(key))


def replay(folder: Path, model: Path, history: Path, out: Path) -> dict:
    torch.set_num_threads(1)
    paths = verify(folder)
    nets, meta = load_predictor(model)
    temporal = flight_history.load(history, meta)
    seen = set(temporal.recordings) | set(meta["train"].values()) | set(meta["validation"].values())
    if any(sha256(p.read_bytes()).hexdigest() in seen for p in paths):
        raise ValueError("Flight used for model development")
    out.mkdir(exist_ok=False)
    events: list[dict] = []
    details = {}
    with (out / "updates.jsonl").open("x") as log:
        for path in paths:
            # Each file starts from the same immutable checkpoint.
            agent = Learner(nets, temporal)
            samples = measurements(path)
            start = len(events)
            for part, rows in enumerate(segments(samples)):
                for i, row in enumerate(rows):
                    event = agent.ingest(
                        dict(source=f"{path.stem}-{part}", t=i, values=row.tolist()), "recorded"
                    )
                    if event is None:
                        continue
                    event["persistence"] = ACTIONS[int(directions(rows[i - 1 : i, 3:6]))]
                    log.write(json.dumps(event, allow_nan=False) + "\n")
                    events.append(event)
            if agent.rejected or agent.gaps or start == len(events):
                raise ValueError("Invalid flight replay")
            log.flush()
            details[path.stem] = dict(
                samples=len(samples),
                gaps=int((samples[:, 0].diff() != 100).sum()),
                correct=agent.hits,
                total=agent.scored,
            )
            print(
                json.dumps(
                    dict(
                        epoch=len(details),
                        epochs=len(paths),
                        one_second=metrics(events, "predicted")["accuracy"],
                        macro=metrics(events, "predicted")["macroRecall"],
                    )
                ),
                flush=True,
            )
    report = dict(
        source="https://doi.org/10.5281/zenodo.14658376",
        bank=BANK,
        files=details,
        horizon_seconds=1,
        initial=agent.initial,
        threshold=0.90,
        scores={k: metrics(events, k) for k in ("persistence", "baseline", "predicted")},
    )
    (out / "results.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "model", "history", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    replay(args.folder, args.model, args.history, args.out)
