from __future__ import annotations

import numpy as np
import pytest
import torch
from scripts.flight_intent import goal_errors, shifted, Intent, masked_loss


def test_missing_old_future_and_incomplete_setpoints_are_never_backfilled():
    t = np.array([10, 20, 50, 500000])
    s = np.full((4, 11), np.nan)
    s[:, 3:6] = [[1, 2, 3], [4, 5, 6], [7, np.nan, 9], [9, 9, 9]]
    anchors = np.array([0, 10, 19, 20, 49, 50, 499999])
    v = torch.ones(len(anchors), 3)
    x = goal_errors(t, s, anchors, v)
    assert torch.isnan(x[[0, 5, 6]]).all()
    assert torch.allclose(
        x[1:5], torch.tensor([[1, -4, -2], [1, -4, -2], [4, -7, -5], [4, -7, -5.0]])
    )
    assert torch.allclose(x, goal_errors(t[:-1], s[:-1], anchors, v), equal_nan=True)
    assert torch.isnan(goal_errors(t[:1], s[:1], np.array([250010]), v[:1])).all()
    assert torch.isnan(goal_errors(t[:0], s[:0], anchors, v)).all()
    with pytest.raises(ValueError):
        goal_errors(t[::-1], s, anchors, v)


def test_shift_preserves_missingness_and_never_mixes_sources():
    y = torch.tensor([1.0, float("nan"), 2.0, 3.0, 4.0, 10.0, 20.0])[:, None].repeat(1, 3)
    x = shifted(y, ["a"] * 5 + ["b"] * 2)
    assert torch.allclose(x, y[[3, 1, 4, 0, 2, 6, 5]], equal_nan=True)
    assert y[0, 0] == 1


def test_no_setpoints_as_features_and_prediction_has_signed_axes():
    net = Intent().eval()
    x = torch.zeros(3, 174)
    expert = torch.tensor([1, 0, 1])
    logits, q, k = net(x, expert)
    assert logits.shape == (3, 4, 7) and q.shape == k.shape == (3, 7, 16)
    assert net.estimate(x, expert).shape == (3, 3)
    with pytest.raises(ValueError):
        net(torch.ones(3, 177), expert)


def test_no_loss_or_gradients_on_unavailable_labels():
    x = torch.ones(3, 3, requires_grad=True)
    y = torch.full_like(x, float("nan"))
    z = masked_loss(x, y)
    assert z.item() == 0.0
    y[1] = torch.tensor([0.0, 1.0, 2.0])
    masked_loss(x, y).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert not x.grad[[0, 2]].any() and x.grad[1].abs().sum() > 0


def test_projection_receives_gradients_only_from_eligible_rows():
    torch.manual_seed(758)
    net = Intent()
    x = torch.randn(8, 174)
    routes = torch.arange(8) % 2
    y = torch.ones(8, 3)
    y[:4, 1] = float("nan")
    _, _, _, delta = net.outputs(x, routes)
    before = net.estimate(x, routes)
    # Dropout is active during training. Check exact agreement in inference mode.
    net.eval()
    assert torch.allclose(net.outputs(x, routes)[3].sinh(), net.estimate(x, routes))
    assert before.isfinite().all()
    delta.retain_grad()
    masked_loss(delta, y).backward()
    assert delta.grad is not None and not delta.grad[:4].any()
    assert delta.grad[4:].abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.request.parameters())


def test_reference_error_probe_preserves_missing_coverage():
    from scripts.intent_trial import recovery

    y = torch.tensor([[3.0, 4.0, 0.0], [float("nan"), 1.0, 2.0]])
    s = recovery(y, {"held": torch.tensor([[3.0, 3.0, 0.0], [9.0, 9.0, 9.0]])})
    assert (s["n"], s["total"]) == (1, 2)
    assert s["errors"]["held"] == dict(mae=[0.0, 1.0, 0.0], rmse=1.0)
    assert s["errors"]["zero"]["rmse"] == 5.0
    with pytest.raises(ValueError):
        recovery(y, {"incomplete": torch.zeros(1, 3)})
    with pytest.raises(ValueError):
        recovery(y[1:], {})


def test_gate_rejects_climb_misses_at_high_overall_accuracy():
    from scripts.impulse_trial import forecast_gate
    from copy import deepcopy

    m = dict(
        n=1000,
        accuracy=0.95,
        correct=950,
        macroRecall=0.94,
        confusion=torch.eye(7).tolist(),
        changed=dict(n=130, correct=120),
        steady=dict(n=870, correct=830),
        predictedClimbs=40,
        climbsCorrect=39,
        climbs=41,
    )
    candidate = dict(
        fixed=m, adaptive=deepcopy(m), intervals=dict(fixed=[0.91, 0.98], adaptive=[0.92, 0.98])
    )
    starts = {k: dict(start=dict(n=10, correct=9)) for k in ("fixed", "adaptive")}

    def passed():
        return forecast_gate("transfer", candidate, candidate, candidate, starts, 18)

    assert passed()
    starts["adaptive"]["start"]["correct"] = 8
    assert not passed()
    starts["adaptive"]["start"]["correct"] = 10
    candidate["intervals"]["adaptive"][0] = 0.899
    assert not passed()
