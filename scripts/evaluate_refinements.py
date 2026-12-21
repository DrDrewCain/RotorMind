"""Paired local evaluation of the optional multimodal refinements on fixed Q8 latents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

from .live_world import combine, initialize
from .task_adapter import latents
from .world_adapter import feedback
from .world_batches import Batch, Inputs, markers, remember, validation, worlds
from .world_inputs import REGRESSION, CHALLENGE
from .world_intent import corpus, vectorize

# Additional authored paraphrases. These are evaluation fixtures, never training data.
PARAPHRASES = (
    (
        "your power reserve has dipped below five percent go replenish it",
        "get some juice from a charging dock",
        "put yourself on mains power",
        "we are out of battery please take care of that",
        "go juice up",
        "power is nearly gone find an outlet",
        "find the charging rack behind the hangar",
        "cells down to their last bar",
        "get your battery topped off before the next job",
        "charge up next to home base",
        "your battery needs a boost",
        "can you hook up to the charger",
        "restore your energy reserves at station five",
        "head for a battery swap",
        "take a break to refuel",
    ),
    (
        "report anything unusual along the embankment",
        "give that bridge a once over",
        "see whether the runway is clear",
        "get a good view of the chimney",
        "look for a gap in the fence",
        "search the power station",
        "inspect the roof back at base",
        "see what happened by the docks",
        "take a photo of the entrance",
        "watch for cars leaving the lot",
        "survey the solar cells",
        "check for cracks in the landing pad",
        "keep an eye on the eastern gate",
        "monitor the warehouse for activity",
        "examine the rear side of the tower",
    ),
    (
        "mission complete return to your launch location",
        "meet me back at the takeoff spot",
        "back to the airstrip now please",
        "time to head to base camp",
        "get yourself back to the pilot",
        "wrap it up and fly home",
        "turn around and come back here",
        "take the drone home",
        "return to the original starting point",
        "make your way to the home station",
        "land where you took off",
        "recall the aircraft to our base",
        "return to headquarters after the inspection",
        "come back for the evening",
        "we are done here return to the launchpad",
    ),
)


def prompts() -> list[str]:
    phrases = [t for group in PARAPHRASES for t in group]
    known = {s.casefold() for s, _ in corpus()} | {s.casefold() for group in CHALLENGE + REGRESSION for s in group}
    if len(set(phrases)) != len(phrases) or known.intersection(t.casefold() for t in phrases):
        raise ValueError("Repeated evaluation phrase")
    return phrases


def evaluate(
    root: Path, frames: Path, initial: Path, audio: Path, *, command: Path | None = None, seam: Path | None = None
) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(834)
    source = Inputs(root, frames)
    transfer = command is not None or seam is not None
    before, meta = initialize(source, initial, None, audio if transfer else None)
    if meta.get("coreStep"):
        raise ValueError("Use a Q8 adapter checkpoint without FP32 updates")
    after, _ = initialize(source, initial, None, audio, command, seam)

    @torch.no_grad()
    def compare(probes: list[Batch]) -> list[dict]:
        return [combine(feedback(net.model(b), b)[0] for b in probes) for net in (before, after)]

    batches, excluded = validation(source)
    phrases = prompts()
    text, manifest = latents(root / "core", [dict(input=t) for t in phrases], [], False)
    if manifest != source.text["manifest"]:
        raise ValueError("Changed core")
    extra = dict(
        text=text,
        intent=torch.tensor([i for i, g in enumerate(PARAPHRASES) for _ in g]),
        lexicon=vectorize(phrases),
    )
    clips = source.audio["test"].copy()
    random.Random(7003).shuffle(clips)
    gen = torch.Generator().manual_seed(78211)
    templates, _, _ = worlds(81007, 1)
    prior = remember(markers(templates, 8, gen))
    fresh = []
    for i in range(0, len(clips), 64):
        b = source.speech(clips[i : i + 64], gen, i)
        b.update(markers(templates, 8, gen))
        b.update(prior)
        prior = remember(b)
        fresh.append(b)
    views = [dict(panorama=source.panorama(city, gen, 1.12, 6.0)) for city in source.test_cities]
    return dict(
        order=["refined", "transfer"] if transfer else ["previous", "refined"],
        control=before.digest,
        manifest=manifest,
        initial=meta["digest"],
        candidate=after.digest,
        excluded=excluded,
        fixed=compare(batches),
        freshLanguage=compare([extra]),
        newNoise=compare(fresh),
        newNoisePanorama=compare(views),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frames", "initial", "audio", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--command", type=Path)
    parser.add_argument("--seam", type=Path)
    args = parser.parse_args()
    result = evaluate(args.root, args.frames, args.initial, args.audio, command=args.command, seam=args.seam)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
