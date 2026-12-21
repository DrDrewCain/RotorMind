import pytest
import torch
from scripts.flight_lift import context, cluster_weights


def test_lift_state_is_causal_resets_and_matches_dense_training():
    v = torch.zeros(701, 3)
    v[63:165, 1] = 0.3
    v[265:380, 1] = -0.6
    v[600:, 0] = 0.7
    hist = v.unfold(0, 21, 1).transpose(1, 2)
    replay = hist[::20]
    a = context(replay, ["a"] * len(replay), 20)
    torch.testing.assert_close(a, context(hist, ["b"] * len(hist), 1)[::20])
    assert a[0, 0] == 0
    assert a[6, 0] > 0.5
    assert a[19, 0] == 0
    assert a[0, 2] == pytest.approx(1)
    assert a[2, 2] == pytest.approx(3)
    assert a[3, 2] == 0
    for n in (2, 7, 16, 35):
        recent = replay[max(0, n - 16) : n]
        torch.testing.assert_close(a[n - 1], context(recent, ["x"] * len(recent), 20)[-1])
    x = torch.cat([replay, replay])
    repeated = context(x, ["first"] * len(a) + ["second"] * len(a), 20)
    torch.testing.assert_close(repeated, a.repeat(2, 1))
    with pytest.raises(ValueError):
        context(x, ["first"] * len(x), 20)


def test_event_influence_is_bounded_and_does_not_cross_segments():
    active = torch.tensor([1, 1, 0, 1, 1, 1, 0, 1], dtype=torch.bool)
    w, n = cluster_weights(active, ["a"] * 4 + ["b"] * 4, 20)
    assert n == 4
    assert w.tolist() == [2, 2, 1, 3, 2, 2, 1, 3]
    w, n = cluster_weights(active, ["a"] * 4 + ["b"] * 4, 1)
    assert n == 2 and w.max() == 9 and w[2] == 1


def test_residual_starts_at_spatial_and_only_changes_last_horizon():
    from scripts.flight_lift import SPATIAL, STATE, inputs
    from scripts.flight_revisit import Revisit
    from scripts.lift_trial import student

    torch.manual_seed(124)
    prior = Revisit("spatial").eval()
    net = student(prior)
    x = torch.randn(4, SPATIAL + STATE) * 0.25
    routes = torch.tensor([0, 1, 0, 1])
    with torch.no_grad():
        base = prior(x[:, :SPATIAL], routes)[0]
        torch.testing.assert_close(net(x, routes)[0], base)
        net.lift[-1].weight.normal_()
        forecast = net(x, routes)[0]
        torch.testing.assert_close(forecast[:, :3], base[:, :3])
        delta = net.lift(inputs(x, base)).squeeze(-1)
        torch.testing.assert_close(forecast[:, -1], base[:, -1] + delta)
        changed = x.clone()
        changed[:, SPATIAL:] += 1
        assert not torch.equal(forecast[:, -1], net(changed, routes)[0][:, -1])


def test_event_weighting_changes_only_the_training_objective():
    from scripts.lift_trial import cost
    from scripts.revision_trial import Examples

    logits = torch.zeros(3, 4, 7)
    logits[0, -1, 3] = -5
    data = Examples(
        torch.zeros(3, 7, 1),
        logits,
        torch.tensor([3, 0, 0]),
        torch.tensor([3.0, 1.0, 1.0]),
        torch.empty(3, 0),
        torch.empty(3, 0, dtype=torch.bool),
    )
    model = torch.nn.Identity()
    pred, weighted = cost("event", model, data)
    for mode in ("armed", "airborne"):
        base, plain = cost(mode, model, data)
        assert torch.equal(pred, base)
        assert weighted > plain


def test_ground_extension_cannot_relax_cohort_selection(tmp_path):
    from scripts.public_flight import selection, cohort

    with pytest.raises(ValueError, match="reserved aircraft"):
        selection(tmp_path, training_tail=tmp_path / "tail")
    with pytest.raises(ValueError, match="training only"):
        cohort(tmp_path, [], "transfer", [], training_extension=True)
    with pytest.raises(ValueError, match="Reserved for evaluation"):
        cohort(tmp_path, [], "train", [], next_sample=True, include_ground=True)


def test_post_score_landing_labels_separate_clock_shift_from_liftoff():
    import numpy as np
    from scripts.lift_audit import phases

    flags = np.array([0, 1_100_000, 2_100_000, 4_000_000, 8_000_000, 11_000_000])
    landed = np.array([1, 1, 0, 0, 1, 0])
    issue = np.array([1_000_000, 2_000_000, 3_000_000, 5_000_000, 7_500_000, 8_500_000, 9_500_000])
    assert phases(flags, landed, issue) == [
        "ground",
        "before_liftoff",
        "after_liftoff",
        "airborne",
        "before_landing",
        "after_landing",
        "ground",
    ]
    with pytest.raises(ValueError):
        phases(flags, landed, issue - 1)
