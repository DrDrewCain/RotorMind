import pytest
import torch

from scripts.harmonic_flight import clock_features, oscillation, evidence, Harmonic


def test_sine_forecast_and_reversal_without_any_target_input():
    t = torch.arange(-79, 1, dtype=torch.float64) / 10
    v = torch.zeros((1, len(t), 3), dtype=t.dtype)
    v[0, :, 1] = torch.sin(t * torch.pi / 2)
    f = oscillation(v)
    expected = torch.sin(torch.arange(1, 5, dtype=t.dtype) * torch.pi / 8)
    torch.testing.assert_close(f[0, 3, 5:9], expected)
    torch.testing.assert_close(f[0, 4, 5:9], -expected)
    assert f[0, 3, 1].item() == pytest.approx(0.25)
    assert f[0, 3, 3].item() == pytest.approx(1.0)
    mirrored = oscillation(-v)
    torch.testing.assert_close(f[0, 3], mirrored[0, 4])
    still = oscillation(torch.ones_like(v))
    assert not still[:, :, 5:9].any() and not still[:, :, 1:4].any()


def test_clock_features_are_prefix_only_across_dense_and_sparse_samples():
    v = torch.randn(401, 3)
    dense = v.unfold(0, 21, 1).transpose(1, 2)
    sparse = dense[::20]
    x = clock_features(dense, ["one"] * len(dense), 1)
    y = clock_features(sparse, ["one"] * len(sparse), 20)
    assert y.shape == (20, 7, 3, 13)
    torch.testing.assert_close(x[::20], y)
    assert not y[:3].any() and not y[:7, :, 1:].any() and not y[:15, :, 2:].any()
    torch.testing.assert_close(y[:10], clock_features(sparse[:10], ["one"] * 10, 20))
    both = clock_features(torch.cat([sparse, sparse]), ["a"] * 20 + ["b"] * 20, 20)
    torch.testing.assert_close(both[20:], y)
    with pytest.raises(ValueError):
        clock_features(sparse.flip(0), ["a"] * 20, 20)
    with pytest.raises(ValueError):
        clock_features(sparse, ["a"] * 20, 10)


def test_phase_control_hides_forecast_and_margin_not_amplitude():
    h = torch.randn(5, 3)
    logits = torch.randn(5, 4, 7)
    feats = torch.randn(5, 7, 3, 13)
    other = feats.clone()
    other[:, :, :, 5:] += 7
    for key in ("motion", "magnitude"):
        torch.testing.assert_close(evidence(logits, h, feats, key), evidence(logits, h, other, key))
    assert not torch.equal(evidence(logits, h, feats, "phase"), evidence(logits, h, other, "phase"))
    assert not torch.equal(
        evidence(logits, h, feats, "magnitude"), evidence(logits, h, feats, "motion")
    )
    with pytest.raises(ValueError):
        Harmonic("future")


def test_initial_readout_leaves_sparse_dynamics_unchanged():
    model = Harmonic("phase").eval()
    x = torch.randn(3, 740)
    expert = torch.tensor([0, 1, 0])
    with torch.no_grad():
        before = super(Harmonic, model).estimate(x, expert)
        full = torch.cat([x, torch.randn(3, 7 * 3 * 13)], 1)
        after = model.estimate(full, expert)
    for old, new in zip(before, after, strict=True):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


def test_field_gate_fails_without_support_or_when_adaptation_regresses():
    from copy import deepcopy
    from scripts.harmonic_trial import accept

    outcome = dict(
        n=600,
        correct=550,
        accuracy=550 / 600,
        macroRecall=0.93,
        changed=dict(n=160, correct=150),
        steady=dict(n=440, correct=400),
        predictedClimbs=40,
        climbs=40,
        climbsCorrect=38,
        confusion=torch.eye(7).tolist(),
    )
    reference = dict(
        fixed=deepcopy(outcome),
        adaptive=deepcopy(outcome),
        intervals=dict(fixed=[0.901, 0.95], adaptive=[0.902, 0.95]),
    )
    arms = {k: deepcopy(reference) for k in ("prior", "motion", "magnitude", "phase")}
    climbs = {"phase": {m: dict(start=dict(n=10, correct=9)) for m in ("fixed", "adaptive")}}
    assert accept("transfer", arms, climbs, 10)
    assert not accept("transfer", arms, climbs, 9)
    arms["phase"]["adaptive"]["correct"] -= 1
    assert not accept("transfer", arms, climbs, 10)
    arms["phase"]["adaptive"]["correct"] += 1
    arms["phase"]["intervals"]["adaptive"][0] = 0.899
    assert not accept("transfer", arms, climbs, 10)
    climbs["phase"]["adaptive"]["start"] = {"n": 0, "correct": 0}
    assert not accept("euroc", arms, climbs, 4)


def test_masked_history_never_infers_phase_from_unavailable_measurements():
    h = torch.zeros(1, 21, 3)
    assert not clock_features(h, ["a"], 20).any()
    h[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        clock_features(h, ["a"], 20)
    with pytest.raises(ValueError):
        oscillation(torch.ones(1, 39, 3))
