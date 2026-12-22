"""Local phonetic recovery experiment using TorchAudio's LibriSpeech ASR reference.

This second encoder is for offline error analysis only. Do not issue orders.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from .command_boundary import WORDS, phrase
from .recorded_words import digest
from src.speech.command_encoder import MAX_SAMPLES, THRESHOLD

REFERENCE = "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d"


def isolated(logits: Tensor, alphabet: tuple[str, ...], *, full_phrase: bool = False) -> int:
    if (
        logits.ndim != 2
        or logits.shape[1] != len(alphabet)
        or not logits.isfinite().all()
        or not len(logits)
        or not alphabet
        or alphabet[0] != "-"
    ):
        raise ValueError("Invalid CTC input")
    prob, ids = logits.log_softmax(1).max(1)
    # One peak per run, merging repeats before discarding blanks.
    labels, runs = torch.unique_consecutive(ids, return_inverse=True)
    peaks = prob.new_full((len(labels),), -torch.inf)
    peaks.scatter_reduce_(0, runs, prob, reduce="amax")
    letters = (labels != 0) & (labels != alphabet.index("|"))
    if not letters.any() or peaks[letters].mean().exp() < THRESHOLD:
        return 0
    text = "".join(alphabet[i] for i in labels.tolist() if i).strip("|").lower()
    if full_phrase:
        return phrase(text.replace("|", " "), True)
    return WORDS.get(text, 0)


class PhoneticProbe:
    def __init__(self, path: Path) -> None:
        from torchaudio.models import wav2vec2_base
        from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H

        if digest(path) != REFERENCE:
            raise ValueError("Unexpected LibriSpeech reference")
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.alphabet = WAV2VEC2_ASR_BASE_960H.get_labels()
        # The Fairseq vocabulary also contains three training-only symbols.
        for k in ("aux.weight", "aux.bias"):
            state[k] = torch.cat([state[k][:1], state[k][4:]])
        self.net = wav2vec2_base(aux_num_out=len(self.alphabet))
        self.net.load_state_dict(state)
        self.net.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, wave: Tensor, *, full_phrase: bool = False) -> int:
        if wave.ndim != 1 or not wave.isfinite().all() or len(wave) > MAX_SAMPLES:
            raise ValueError("Expected a finite mono command")
        if len(wave) < 400:
            return 0
        logits, _ = self.net(wave[None])
        return isolated(logits[0], self.alphabet, full_phrase=full_phrase)
