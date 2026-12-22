"""Offline error analysis only. Speech recognition cannot authorize a flight.

The four correlated paths share the primary acoustic model. Their combination
was proposed after seeing component results on Fluent. A new independent test
is required. The phonetic reference adds a second, offline-only encoder.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor

from src.speech.command_encoder import TEMPERATURE
from .ctc_probe import PhoneticProbe
from .endpoint_audio import windows
from .endpoint_voice import INTENT_TENSOR_SHA256, Bank, predict
from .paired_speech import trim
from .utterance_context import Context, route
from .voice_experiment import encode, microphone
from .voice_transfer import Projection, SpeechFeatures


def agree(paths: Tensor) -> Tensor:
    """One vote per distinct nonzero label. Abstain when labels conflict."""
    if (
        paths.ndim != 2
        or paths.size(0) != 4
        or paths.size(1) == 0
        or paths.dtype != torch.long
        or ((paths < 0) | (paths > 10)).any()
    ):
        raise ValueError("Expected four complete command streams")
    choice = paths.amax(0)
    conflict = ((paths > 0) & (paths != choice)).any(0)
    return choice.masked_fill(conflict, 0)


def load_heads(path: Path) -> tuple[Projection, Context]:
    data = torch.load(path, weights_only=True, map_location="cpu")
    word, context = Projection(), Context()
    word.load_state_dict(data["word"])
    context.load_state_dict(data["context"])
    return word.eval(), context.eval()


def guarded(heads: tuple[Projection, Context], primary: Tensor, keys: Tensor, b: Bank) -> Tensor:
    word, context = heads
    extra = predict(word, keys, b)
    posterior = context(b.pooled()).softmax(1)[:, 1]
    return route(primary, extra, posterior, b.counts)[1]


class AcousticComparison:
    """Process real mono 16 kHz clips. No transcripts, speaker IDs or reference labels."""

    def __init__(
        self, root: Path, original: Path, context: Path, paired: Path, device: str = "cpu"
    ) -> None:
        models = root / "external/voice-audit-weights"
        raw = torch.load(original, weights_only=True, map_location="cpu")
        self.keys = raw["keys"]
        if sha256(self.keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256:
            raise ValueError("Wrong latent keys")
        self.primary = Projection().eval()
        self.primary.load_state_dict(raw["model"])
        self.control = load_heads(context)
        self.paired = load_heads(paired)
        self.encoder = SpeechFeatures(models / "base.en.pt", device)
        self.probe = PhoneticProbe(models / "ls960.pth")

    @torch.no_grad()
    def __call__(self, clips: list[Tensor]) -> tuple[Tensor, Tensor]:
        if not clips or len(clips) > 64:
            raise ValueError("Expected 1 to 64 utterances")
        parts = [windows(w) for w in clips]
        flat = [w for segment in parts for w in segment]
        counts = torch.tensor([len(segment) for segment in parts])
        lengths = torch.tensor([len(w) for w in clips])

        def bank(waves: list[Tensor]) -> Bank:
            x = encode(self.encoder, microphone(waves))
            return Bank(x, torch.zeros_like(counts), counts, lengths)

        b = bank(flat)
        primary = predict(self.primary, self.keys, b)
        control = guarded(self.control, primary, self.keys, b)
        paired = guarded(self.paired, primary, self.keys, b)
        trimmed = guarded(self.paired, primary, self.keys, bank([trim(w) for w in flat]))
        phonetic = paired.clone()
        p, q = [(TEMPERATURE * h(b.x) @ self.keys.T).softmax(1)
                for h in (self.primary, self.paired[0])]
        evidence = torch.maximum(p, q)
        for i, j in enumerate((counts.cumsum(0) - 1).tolist()):
            # The 1% routing floor schedules work only. No low-score label is
            # accepted without a high-confidence isolated phonetic transcript.
            if counts[i] != 1 or paired[i] or evidence[j, [1, 2, 4]].max() < 0.01:
                continue
            word = self.probe(flat[j])
            if word and int(primary[i]) in (0, word) and evidence[j, word] >= 0.01:
                phonetic[i] = word
        decisions = torch.stack([control, paired, trimmed, phonetic])
        return agree(decisions), decisions
