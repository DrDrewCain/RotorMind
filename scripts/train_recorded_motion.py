"""Fit route-free experts. Each fold reserves entire recordings for validation and test."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from .recorded_eval import EUROC, TEST, TRAIN, VALIDATION, trajectory
from .train_flight import fit_flight, load

# Keep the original four-flight test intact. Hold out the remaining seven once each.
FOLDS = (
    (TRAIN, VALIDATION, TEST),
    ((EUROC[3], EUROC[4], *EUROC[8:]), EUROC[6:8], (*EUROC[:3], EUROC[5])),
    ((*EUROC[:3], EUROC[4], EUROC[5], EUROC[8]), EUROC[9:], (EUROC[3], *EUROC[6:8])),
)
Batch = tuple[torch.Tensor, ...]


def combine(batches: list[Batch]) -> Batch:
    return tuple(torch.cat(group) for group in zip(*batches, strict=True))


def split(
    folder: Path, names: tuple[str, ...], stride: int, inertial: bool = False, rotate: bool = False
) -> tuple[Batch, dict[str, str]]:
    batches = []
    hashes = {}
    for name in names:
        raw = (folder / (name + ".csv")).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        for k in range(4 if rotate else 1):
            batches.append(trajectory(raw, stride, inertial=inertial, yaw=k * torch.pi / 8))
    if len(set(hashes.values())) != len(names):
        raise ValueError("Repeated flight")
    return combine(batches), hashes


def fit(
    folder: Path,
    output: Path,
    fold: int,
    simulation: Path | None,
    epochs: int,
    inertial: bool = False,
    rotate: bool = False,
    balanced: bool = False,
) -> None:
    torch.manual_seed(227)
    torch.set_num_threads(2)
    names, selection, test = FOLDS[fold]
    train, seen = split(folder, names, 5, inertial, rotate)
    validation, held = split(folder, selection, 200, inertial)
    if simulation and inertial:
        raise ValueError("Simulation has no measured rotation")
    if simulation:
        # Balance the two sources by sampling before training, never oversampling test windows.
        simulated, keys, _ = load(simulation / "train", motion_only=True)
        ids = torch.randperm(len(simulated[0]))[: len(train[0])]
        train = combine([train, tuple(t[ids] for t in simulated)])
        seen.update(keys)
    output.mkdir(exist_ok=False, parents=True)
    fit_flight(
        folder, output, epochs, train, validation, seen, held, 1.0, True, inertial=inertial, balanced=balanced
    )
    (output / "split.json").write_text(
        json.dumps(dict(fold=fold, test=test, simulated=bool(simulation), rotated=rotate))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--inertial", action="store_true")
    parser.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    parser.add_argument("--simulation", type=Path)
    parser.add_argument("--epochs", type=int, choices=range(1, 201), default=65)
    args = parser.parse_args()
    fit(
        args.folder,
        args.output,
        args.fold,
        args.simulation,
        args.epochs,
        args.inertial,
        args.rotate,
        args.balanced,
    )
