"""Compare periodic ground texture across masked cubemap faces.

Plane coordinates are relative to the unknown camera height. A sweep over
spatial frequencies handles scale. Only visible faces choose the frequencies.
No scene IDs, absolute positions, capture order or privileged image channels.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .panorama_match import FORWARD, RIGHT, UP
from .seam_transfer import balanced_logits

# Opposite horizontal views have conjugate Fourier bases.
FACES = (0, 1, 2, 3, 5)
# Directional fan and oblique harmonics for anisotropic surfaces.
MODES = (
    (0.12, 1.0),
    (-0.12, 1.0),
    (0.0, 1.0),
    (0.24, 1.0),
    (-0.24, 1.0),
    (0.55, 1.667),
    (1.1, 3.33),
    (0.55, 0.667),
    (0.55, 2.667),
)


def _contrast(rgb: Tensor) -> Tensor:
    gray = rgb.float().mean(-1).transpose(0, 1)
    v = gray.flatten(0, 1)[:, None]
    residual = []
    for span in (7, 15):
        low = F.avg_pool2d(v, span, 1, span // 2, count_include_pad=False)
        residual.append((v - low).clamp(-13, 17).reshape_as(gray))
    return torch.stack(residual)


def _spectra(images: Tensor, faces: tuple[int, ...]) -> Tensor:
    face = faces[0]
    axis = torch.linspace(-1 + 1 / 64, 1 - 1 / 64, 64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    rays = FORWARD[face] + RIGHT[face] * x[..., None] + UP[face] * y[..., None]
    # Near the horizon the projected sample spacing diverges.
    mask = rays[..., 1] < -0.175
    below = rays[mask]
    coords = -below[:, [0, 2]] / below[:, 1:2]
    values = images[:, faces][..., mask]
    scale = values.square().mean(-1, keepdim=True).sqrt().clamp_min(4)
    contrast = (values / scale).mean(0)
    phase = coords @ torch.tensor(MODES).T
    responses = []
    # Stream blocks to avoid retaining a dense pixels x frequencies x modes table.
    for freq in torch.arange(3.0, 52.0, 0.16).split(32):
        a = phase[:, None, :] * freq[None, :, None]
        basis = torch.stack((a.cos(), a.sin()), -1).flatten(1)
        response = contrast @ basis
        responses.append(response.unflatten(-1, (len(freq), len(MODES), 2)))
    spectrum: Tensor = torch.cat(responses, dim=2) / (contrast.size(-1) ** 0.5)
    if len(faces) == 2:
        spectrum[1, ..., 1].neg_()
    return spectrum


@torch.no_grad()
def plane_scores(rgb: Tensor) -> Tensor:
    """One query by candidate matrix per face. A sky-facing view gets zero."""
    if (
        rgb.device.type != "cpu"
        or rgb.dtype != torch.uint8
        or rgb.ndim != 5
        or rgb.shape[1:] != (6, 64, 64, 3)
        or not 1 <= len(rgb) <= 64
    ):
        raise ValueError("Expected 1–64 CPU RGB cubemaps at 64 pixels per face")
    images = _contrast(rgb)
    desc: dict[int, Tensor] = {}
    for pair in ((0, 2), (1, 3), (5,)):
        for face, signal in zip(pair, _spectra(images, pair), strict=True):
            desc[face] = signal
    scores = torch.zeros(6, len(rgb), len(rgb))
    for face in FACES:
        # Exclude the masked view explicitly, even from normalization and scale selection.
        visible = torch.stack([desc[k] for k in FACES if k != face]).sum(0) / 2
        power = visible[:, :, :5].square().sum((-1, -2))
        attention = (2 * power).softmax(-1)[..., None, None]
        query = visible * attention

        def similarity(start: int, end: int) -> Tensor:
            a = query[:, :, start:end].flatten(1)
            b = desc[face][:, :, start:end].flatten(1)
            return (a @ b.T).clamp(-10, 20)

        scores[face] = 0.4 * (similarity(0, 5) + similarity(5, len(MODES)))
    return scores


def refine_scores(seams: Tensor, plane: Tensor) -> Tensor:
    if (
        seams.ndim != 3
        or seams.shape[0] != 6
        or seams.shape[1] != seams.shape[2]
        or seams.shape != plane.shape
        or not plane.isfinite().all()
    ):
        raise ValueError("Expected a finite plane score for every query and candidate")
    updated = balanced_logits(seams + plane)
    return torch.cat((updated[:4], seams[4:5], updated[5:]), 0)
