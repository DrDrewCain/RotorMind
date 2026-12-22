"""Optional, offline full-utterance check. This experiment cannot issue orders.

The second pass uses the decoder of the existing local English reference model.
Recognizing one word does not verify who spoke or which device they addressed.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import torch
from torch import Tensor
from src.speech.command_encoder import THRESHOLD
from .command_audio import phrases
from .recorded_words import digest
from .voice_transfer import ENCODER_PARENT

WORDS = {"stop": 1, "pause": 1, "resume": 2, "survey": 4}
ELIGIBLE = frozenset(WORDS.values())


PHRASES = {text.casefold(): k for k, text in phrases() if k}


def phrase(text: str, finished: bool) -> int:
    """Match the complete decoded utterance, including any qualifiers or negations."""
    if not finished:
        return 0
    match = re.fullmatch(r"([a-z]+(?: +[a-z]+)*)[.!]*", text.strip().casefold())
    return PHRASES.get(" ".join(match[1].split()), 0) if match else 0


def confirm(proposal: int, decoded: int, confidence: float) -> int:
    """Veto only. Never use recognition alone to substitute or introduce an instruction."""
    if not 0 <= confidence <= 1 or proposal not in range(11) or decoded not in range(11):
        raise ValueError("Invalid command confirmation")
    return proposal if proposal == decoded and confidence >= THRESHOLD else 0


def terminal(text: str, finished: bool) -> int:
    """Only trailing punctuation may follow a single recognized word."""
    if not finished:
        return 0
    word = re.fullmatch(r"([a-z]+)[.!?,]*", text.strip().casefold())
    return WORDS.get(word[1], 0) if word else 0


def check(primary: int, candidate: int, word: int, confidence: float) -> tuple[int, int]:
    """Return strict veto and separately the decoder-assisted decision."""
    if not 0 <= confidence <= 1 or primary not in range(11) or candidate not in ELIGIBLE:
        raise ValueError("Invalid acoustic proposal")
    if primary and candidate != primary:
        raise ValueError("Cannot override a different primary label")
    if word != candidate:
        return 0, 0
    return primary, candidate if confidence >= THRESHOLD else primary


class Boundary:
    def __init__(self, path: Path, device: str) -> None:
        from whisper.model import ModelDimensions, Whisper
        from whisper.tokenizer import get_tokenizer

        if digest(path) != ENCODER_PARENT:
            raise ValueError("Changed English reference")
        data = torch.load(path, weights_only=True, map_location="cpu")
        model = Whisper(ModelDimensions(**data["dims"]))
        model.load_state_dict(data["model_state_dict"])
        self.model = model.requires_grad_(False).eval().to(device)
        self.tokens = get_tokenizer(multilingual=False)
        self.device = device

    @torch.no_grad()
    def __call__(
        self, waves: list[Tensor], *, full_phrase: bool = False
    ) -> list[tuple[int, float]]:
        from whisper.audio import log_mel_spectrogram, pad_or_trim

        if not waves or any(
            x.ndim != 1 or not 256 <= len(x) <= 80000 or not x.isfinite().all() for x in waves
        ):
            raise ValueError("Expected complete short utterances")
        # Whisper's clipping floor is per utterance, including in a batch.
        audio = torch.stack([log_mel_spectrogram(pad_or_trim(x)) for x in waves])
        encoded = self.model.encoder(audio.to(self.device))
        prefix = self.tokens.sot_sequence_including_notimestamps
        ids = torch.tensor([prefix] * len(waves), device=self.device)
        logp: list[list[float]] = [[] for _ in waves]
        text: list[list[int]] = [[] for _ in waves]
        done = [False] * len(waves)
        for _ in range(16 if full_phrase else 6):
            logits = self.model.decoder(ids, encoded)[:, -1]
            score, token = logits[:, : self.tokens.eot + 1].log_softmax(-1).max(-1)
            ids = torch.cat([ids, token[:, None]], 1)
            for i, (p, t) in enumerate(zip(score.tolist(), token.tolist(), strict=True)):
                if done[i]:
                    continue
                logp[i].append(p)
                if t == self.tokens.eot:
                    done[i] = True
                else:
                    text[i].append(t)
            if all(done):
                break
        match = phrase if full_phrase else terminal
        return [
            (match(self.tokens.decode(t), finished), math.exp(sum(p) / len(p)))
            for t, p, finished in zip(text, logp, done, strict=True)
        ]
