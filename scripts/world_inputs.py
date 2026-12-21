"""Prepare local MoE features for short command classification, keeping wordings separate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .task_adapter import latents

# IDs are addressing metadata. Score each distinct wording once, not once per possible ID.
TRAIN = (
    (
        "charge",
        "recharge",
        "battery",
        "charge the battery",
        "replenish energy",
        "recharge at the dock",
        "need power",
        "find charging station",
        "bring battery to full",
        "connect to power",
        "battery refill",
        "visit a charging pad",
        "top off the battery",
        "dock and recharge",
        "get power at the charger",
    ),
    (
        "inspect",
        "survey",
        "monitor",
        "inspect this area",
        "scan the building",
        "check the perimeter",
        "investigate nearby",
        "observe the site",
        "look for damage",
        "watch the landing zone",
        "survey this area",
        "inspect the roof",
        "examine the building",
        "circle around",
        "run a scan",
    ),
    (
        "return",
        "fly home",
        "come home",
        "fly back",
        "go home",
        "come back to the station",
        "return to origin",
        "land at base",
        "fly to the base",
        "get back here",
        "back to the hangar",
        "return to the start",
        "go to home base",
        "bring it home",
        "head back to base",
    ),
)
# The previous stress test. Its aggregate performance was already known during development.
REGRESSION = (
    ("top up", "refill battery", "head to a charger", "dock for power"),
    ("check this area", "look around", "scan the zone", "examine the roof"),
    ("go back", "return to base", "head home"),
)
CHALLENGE = (
    (
        "plug in",
        "my battery is almost empty",
        "locate a power supply",
        "restore your charge",
        "I need you to refuel",
        "use the nearest charging point",
        "find somewhere to recharge",
        "fill the cells",
    ),
    (
        "take a closer look",
        "sweep this neighborhood",
        "get eyes on the bridge",
        "check for leaks",
        "look over those panels",
        "inspect the east wing",
        "monitor that intersection",
        "search the grounds",
    ),
    (
        "come back now",
        "back to where you started",
        "end the sortie and fly home",
        "make your way back",
        "return to the depot",
        "go to the launch pad",
        "time to come home",
        "fly back to headquarters",
    ),
)


def build(root: Path, path: Path) -> None:
    groups = (TRAIN, REGRESSION, CHALLENGE)
    phrases = [(i, k, text) for i, group in enumerate(groups) for k, rows in enumerate(group) for text in rows]
    if len({text.casefold() for _, _, text in phrases}) != len(phrases):
        raise ValueError("Overlapping language splits")
    features, identity = latents(root / "core", [{"input": text} for _, _, text in phrases], [], False)
    if identity != json.loads((root / "states.json").read_bytes())["manifestHash"]:
        raise ValueError("Different speech and language backbones")
    with path.open("xb") as output:
        torch.save(
            dict(
                states=features,
                target=torch.tensor([k for _, k, _ in phrases]),
                split=torch.tensor([i for i, _, _ in phrases]),
                manifest=identity,
                corpus=sha256(json.dumps(groups).encode()).hexdigest(),
            ),
            output,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
