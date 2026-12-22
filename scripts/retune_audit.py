"""Measure the frozen rollout decoder's behavior after adapting the route-free encoder."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .flight_dynamics import Dynamics, inputs, velocity_metrics


@torch.inference_mode()
def measure(model: Dynamics, teacher: Dynamics, series: Tensor) -> dict[str, dict]:
    """Score four lead times from one issue instant. Only the first 21 frames enter the rollout."""
    if not len(series) or series.shape != (len(series), 41, 6) or not series.isfinite().all():
        raise ValueError("Expected complete finite two-second motion windows")
    h = series[:, :21]
    _, path, velocity = model.rollout(h, h.new_zeros(len(h), 4, 25))
    result = {}
    for j, stride in enumerate((5, 10, 15, 20)):
        actual = series[:, 20 + stride, :3]
        # Some recordings supply orientation only up to issue. Their zero padding
        # cannot establish a future embedding, but every velocity is still scored.
        window = series[:, stride : stride + 21]
        measured = (window[:, :, 3:].norm(dim=-1) > 0).all(1)
        loss = None
        if measured.any():
            latent = teacher.encoder(inputs(window[measured]))
            loss = float(F.smooth_l1_loss(path[measured, j], latent, beta=0.2))
        result[str(50 * stride)] = dict(
            **velocity_metrics(h[:, -1, :3], actual, velocity[:, j]),
            latent_loss=loss,
            latent_n=int(measured.sum()),
            max_speed=float(actual.norm(dim=1).max()),
            persistence_rmse=float((actual - h[:, -1, :3]).square().sum(1).mean().sqrt()),
        )
    return result


def diagnostics(models: dict[str, Dynamics], teacher: Dynamics, windows: dict[str, Tensor]) -> dict:
    """Compare embeddings using the same downstream physics readout and issue times."""
    from .world_adapter import fingerprint

    if (
        not models
        or not windows
        or any(
            fingerprint(model.step) != fingerprint(teacher.step)
            or fingerprint(model.velocity) != fingerprint(teacher.velocity)
            for model in models.values()
        )
    ):
        raise ValueError("Expected identical latent and velocity predictors")
    return {
        key: {arm: measure(motion, teacher, series) for arm, motion in models.items()}
        for key, series in windows.items()
    }
