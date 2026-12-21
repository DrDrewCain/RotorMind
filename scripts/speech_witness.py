"""Offline phrase confirmation using existing RotorMind projections of the same audio.

No new order can be created here. Word and phrase evidence share an acoustic
encoder, so agreement is not independent corroboration of operator intent.
"""

from __future__ import annotations

import torch
from torch import Tensor
from src.speech.command_encoder import THRESHOLD


def witness(
    primary: Tensor, direct: Tensor, endpoint: Tensor, word: Tensor, standalone: Tensor
) -> Tensor:
    """Confirm isolated words with literal word experts and phrases with full utterance support."""
    if (
        primary.ndim != 1
        or standalone.shape != primary.shape
        or not standalone.is_floating_point()
        or not standalone.isfinite().all()
        or ((standalone < 0) | (standalone > 1)).any()
    ):
        raise ValueError("Invalid single-word evidence")
    for ids, maximum in ((primary, 10), (direct, 10), (endpoint, 4), (word, 4)):
        if (
            ids.dtype != torch.long
            or ids.shape != primary.shape
            or ((ids < 0) | (ids > maximum)).any()
        ):
            raise ValueError("Unexpected acoustic decisions")
    literal = (primary == 1) | (primary == 2) | (primary == 4)
    agrees = (endpoint == primary) | (word == primary)
    compatible = ((endpoint == 0) | (endpoint == primary)) & ((word == 0) | (word == primary))
    single = (standalone >= THRESHOLD) & literal & agrees & compatible
    phrase = (
        (standalone <= 1 - THRESHOLD)
        & (direct == primary)
        & ((endpoint == 0) | (endpoint == primary))
    )
    return torch.where(single | phrase, primary, 0)
