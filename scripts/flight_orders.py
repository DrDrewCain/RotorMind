"""Imitate dispatch from feasible pre-assignment bids and calibrate trip estimates."""

import gzip
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def facts(
    seconds: float,
    energy: float,
    pickup: float,
    drop: float,
    climb: float,
    payload: float,
    wind: float,
) -> list[float]:
    travel = max(seconds, 1.0)
    return [
        1.0,
        1.0 / travel,
        energy / travel,
        pickup / travel,
        drop / travel,
        climb / travel,
        payload,
        payload * drop / travel,
        wind,
        wind**2,
        seconds,
        energy,
        min(pickup / 15, climb / 5) / travel,
        min(drop / 15, climb / 5) / travel,
    ]


def load_orders(folder: Path) -> tuple[list, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    choices, inputs, quotes, labels = [], [], [], []
    counts = {"orders": 0, "no_options": 0, "deferred": 0, "single": 0, "multiple": 0}
    for path in sorted(folder.glob("drone-*.json.gz")):
        episode = json.loads(gzip.decompress(path.read_bytes()))
        decisions = {decision["id"]: decision for decision in episode["decisions"]}
        for order in episode["choices"]:
            counts["orders"] += 1
            options = order["options"]
            decision = decisions.get(order["id"])
            if not options:
                counts["no_options"] += 1
                continue
            if not decision or abs(order["at"] - decision["at"]) > 0.001:
                counts["deferred"] += 1
                continue
            counts["single" if len(options) == 1 else "multiple"] += 1
            matrix = torch.tensor(
                [[o["seconds"], o["energy"], o["wind"], o["load"]] for o in options]
            )
            distances = [o["distance"] for o in options]
            selected = decision["machine"]["id"]
            index = next((i for i, o in enumerate(options) if o["id"] == selected), -1)
            choices.append((matrix, index, distances.index(min(distances))))
            actual, quote = decision["outcome"], decision["quote"]
            if not actual or not actual["delivered"] or not quote:
                continue
            pickup, drop = quote["legs"]
            wind = decision["air"]["windSpeed"] if episode["meta"]["weather"] else 0.0
            inputs.append(
                facts(
                    quote["seconds"],
                    quote["energy"],
                    pickup["length"],
                    drop["length"],
                    round(pickup["climb"] + drop["climb"]),
                    decision["order"]["payload"],
                    round(wind),
                )
            )
            quotes.append([quote["seconds"], quote["energy"]])
            labels.append([actual["seconds"], actual["energy"]])
    return choices, torch.tensor(inputs), torch.tensor(quotes), torch.tensor(labels), counts


def fit_orders(folder: Path) -> dict:
    choices, x, q, y, counts = load_orders(folder)
    # Learn a pairwise preference from the selected action. Neither final bid
    # value nor assignment, errand state or outcome is an input at inference.
    pairs = torch.cat([m - m[i] for m, i, _ in choices if i >= 0 and len(m) > 1])
    rank = torch.zeros(4, requires_grad=True)
    trainer = torch.optim.LBFGS([rank], max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        trainer.zero_grad()
        loss = F.softplus(-(pairs @ rank)).mean() + 0.00001 * rank.square().sum()
        loss.backward()
        return loss

    trainer.step(closure)
    # Robust regression on relative error, independently for time and battery.
    scale = x.square().mean(0).sqrt().clamp_min(0.0001)
    design = x / scale
    residual = y / q - 1
    coeffs = []
    for column in residual.T:
        weight = torch.ones(len(column))
        for _ in range(12):
            left = design.T * weight
            beta = torch.linalg.solve(left @ design + torch.eye(x.size(1)) * 2.0, left @ column)
            weight = 0.06 / (column - design @ beta).abs().clamp_min(0.06)
        coeffs.append((beta / scale).tolist())
    return {
        "rank": rank.detach().tolist(),
        "calibration": coeffs,
        "counts": counts,
        "delivered": len(x),
    }


def assess_orders(folder: Path, model: dict) -> dict:
    choices, x, q, y, counts = load_orders(folder)
    rank = torch.tensor(model["rank"])
    multi = [(m, i, near) for m, i, near in choices if len(m) > 1]
    agreement = {
        "nearest": sum(i == near for _, i, near in multi),
        "learned": sum(int((m @ rank).argmin()) == i for m, i, _ in multi),
    }
    corrected = q * (1 + (x @ torch.tensor(model["calibration"]).T).clamp(-0.4, 0.4))

    def score(p: torch.Tensor) -> dict:
        hits = (p - y).abs() <= 0.1 * y
        return {
            "count": len(y),
            "within10pct": hits.float().mean(0).tolist(),
            "both": float(hits.all(1).float().mean()),
            "mae": (p - y).abs().mean(0).tolist(),
        }

    return {
        "coverage": counts,
        "agreementMultiple": agreement,
        "targets": ["seconds", "batteryPercentagePoints"],
        "planner": score(q),
        "calibrated": score(corrected),
    }
