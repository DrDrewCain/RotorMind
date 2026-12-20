"""Bind short flight vocabulary to a trainable character n-gram residual."""

from __future__ import annotations

from hashlib import blake2s
import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .world_inputs import TRAIN

WIDTH = 8192
# Operator vocabulary, with both terse and indirect descriptions of the three intents.
EXAMPLES = (
    (
        "low battery warning",
        "my batteries are depleted",
        "recharge your cells",
        "battery is running low",
        "low on power",
        "connect the plug",
        "plug into the dock",
        "plug yourself in at the station",
        "bring the charge level up",
        "get a fresh battery",
        "seek a charging point",
        "use the charger",
        "restore battery power",
        "need a top up",
        "fill your battery pack",
        "refuel the aircraft",
        "refill the energy cells",
        "top up the cells",
        "run a charging cycle",
        "locate the power inlet",
        "land on the recharging platform",
        "switch to charging mode",
        "get refueled",
        "almost out of energy",
        "need to power up",
        "battery empty",
        "supply more power",
        "go recharge at the closest station",
    ),
    (
        "take a look above the field",
        "get a visual on the street",
        "check for signs of wear",
        "keep eyes on the tower",
        "search the field",
        "look at the conveyor",
        "watch traffic",
        "scan around the hangar",
        "run a visual inspection",
        "monitor the entrance",
        "take another look",
        "perform an aerial sweep",
        "survey the district",
        "examine the container",
        "inspect from closer up",
        "search for the missing box",
        "check on the shipment",
        "look closely at the gate",
        "pass over the trees",
        "observe the road",
        "recheck the wall",
        "sweep the northern block",
        "look under the crane",
        "check the water main",
        "circle the structure",
        "scan the courtyard",
        "inspect the array",
        "get a closer view",
    ),
    (
        "head to base",
        "go to the departure point",
        "come back to me",
        "head for home",
        "return to the airfield",
        "go back to headquarters",
        "call off the mission and return",
        "land at the launch site",
        "back to the starting location",
        "get back to work base",
        "recall the drone",
        "return to the pad",
        "head back",
        "make it back here",
        "back to the launch point",
        "start the return trip",
        "back where we began",
        "go to the depot",
        "back to where the flight started",
        "home again",
        "go to the runway",
        "get to the hangar",
        "return to sender",
        "fly to headquarters",
        "finish the flight back at base",
        "go to origin",
        "back to the pilot",
        "fly back now",
    ),
)
TEMPLATES = (
    "{}",
    "drone please {}",
    "could you {} now",
    "team I need you to {}",
    "when you can {} please",
    "your next task is to {}",
    "go ahead and {}",
)


def corpus() -> list[tuple[str, int]]:
    return [
        (prefix.format(text), k)
        for k, original in enumerate(TRAIN)
        for text in original + EXAMPLES[k]
        for prefix in TEMPLATES
    ]


def vectorize(rows: list[str]) -> Tensor:
    """Use text alone. No intent labels, row IDs or evaluation vocabulary at inference."""
    values = torch.zeros(len(rows), WIDTH)
    for i, phrase in enumerate(rows):
        for word in re.findall(r"[a-z]+", phrase.casefold()):
            tagged = "^" + word + "$"
            tokens = [tagged] + [tagged[j : j + n] for n in (3, 4) for j in range(len(tagged) - n + 1)]
            for token in tokens:
                index = int.from_bytes(blake2s(token.encode(), digest_size=4).digest(), "little") % WIDTH
                values[i, index] += 1 / len(tokens) ** 0.5
    return F.normalize(values, dim=1)


def fit() -> nn.Linear:
    """Ridge regression on the small corpus, in sample space."""
    examples = corpus()
    x = vectorize([phrase for phrase, _ in examples])
    labels = F.one_hot(torch.tensor([k for _, k in examples]), 3).float() - 1 / 3
    head = nn.Linear(WIDTH, 3, bias=False)
    coeff = torch.linalg.solve(x @ x.T + 0.15 * torch.eye(len(x)), labels)
    with torch.no_grad():
        head.weight.copy_((x.T @ coeff).T)
    return head
