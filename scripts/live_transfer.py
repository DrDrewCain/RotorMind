"""Optional local acoustic evidence for a live shadow experiment.

The projection and audio feature extractor are fixed inputs to the trainable
RotorMind pathways. No decoder, microphone or online service is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from src.speech.command_encoder import MAX_SAMPLES
from .voice_transfer import ENCODER_PARENT, Projection, SpeechFeatures
from .world_adapter import Online, fingerprint
from .world_batches import Batch


class AcousticPrior:
    def __init__(self, directory: Path, encoder: Path, device: str, source: dict) -> None:
        report = json.loads((directory / "results.json").read_bytes())
        if not source or source != report["source"] or report["encoder"] != ENCODER_PARENT:
            raise ValueError("Acoustic source does not match the initial core and adapter")
        record = torch.load(directory / "projection.pt", map_location="cpu", weights_only=True)
        self.net = Projection().eval().requires_grad_(False)
        self.net.load_state_dict(record["model"])
        digest = fingerprint(self.net)
        if digest != record["digest"] or digest != report["projection"]:
            raise ValueError("Mismatched acoustic projection")
        self.encoder = SpeechFeatures(encoder, device)
        self.identity = dict(
            source=source,
            projection=digest,
            encoder=ENCODER_PARENT,
            frozenParameters=sum(p.numel() for m in (self.net, self.encoder.encoder) for p in m.parameters()),
        )

    @torch.no_grad()
    def features(self, batch: Batch) -> Tensor | None:
        if "speech" not in batch:
            return None
        if "wave" not in batch or "samples" not in batch or len(batch["wave"]) != len(batch["speech"]):
            raise ValueError("Missing or misaligned waveform")
        wave = batch["wave"][:, :MAX_SAMPLES]
        samples = batch["samples"].clamp(max=MAX_SAMPLES)
        output: Tensor = self.net(self.encoder(wave, samples))
        return output


def bound_updates(online: Online) -> None:
    """Per-run trust regions around training weights, independent of validation scores."""
    sem = online.model.semantic
    if sem.command is None or sem.acoustic is None or online.model.seam is None:
        raise ValueError("Expected a refined command and panorama checkpoint")
    online.limit_drift(list(sem.sound.parameters()), 0.01)
    online.limit_drift(list(sem.acoustic.parameters()), 0.01)
    online.limit_drift(list(sem.command.parameters()), 0.01)
    online.limit_drift([sem.keys], 0.005)
    online.limit_drift(list(online.model.panorama.parameters()), 0.025)
    online.limit_drift(list(online.model.seam.parameters()), 0.025)
