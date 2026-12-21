import torch
import pytest
from scripts.transition_time import labels, marginal, timed_loss, Timing
from scripts.train_flight import directions


def test_first_departure_is_not_necessarily_the_terminal_direction() -> None:
    v = torch.zeros(4, 21, 3)
    v[0, 4:6, 0] = 0.5
    v[1, 20, 1] = 0.4
    v[2, 1:, 2] = -0.5
    result = labels(v)
    assert result.when.tolist() == [1, 9, 0, 10]
    assert result.first.tolist() == [1, 3, 6, 0]
    assert result.end.tolist() == [0, 3, 6, 0]
    with pytest.raises(ValueError):
        labels(v[:, :20])


def test_no_change_forces_same_endpoint_without_hiding_returns() -> None:
    now = torch.arange(7)
    when = torch.zeros(7, 11)
    conditional = torch.zeros(7, 10, 7)
    log = marginal(when, conditional, now)
    torch.testing.assert_close(log.exp().sum(1), torch.ones(7))
    torch.testing.assert_close(log.exp().diagonal(), torch.full((7,), 1 / 11 + 10 / 77))
    when[:, 10] = 70
    assert torch.equal(marginal(when, conditional, now).argmax(1), now)


def test_no_departures_has_finite_gradients_in_both_arms() -> None:
    v = torch.zeros(5, 21, 3)
    for timed in (False, True):
        model = Timing()
        p = model(torch.randn(5, 224), torch.tensor([0, 1, 0, 0, 1]), directions(v[:, 0]))
        loss = timed_loss(p, labels(v), timed)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(
            torch.isfinite(param.grad).all() for param in model.parameters() if param.grad is not None
        )


def test_masked_futures_cannot_change_features_or_feedback() -> None:
    from scripts.dynamics_trial import Bank, Dynamics
    from scripts.transition_time import observe, replay

    torch.manual_seed(97)
    model = Timing().eval()
    encoder = Dynamics().eval()
    poses = torch.randn(2, 81, 6)
    stream = torch.stack([poses[:, i : i + 41] for i in (0, 20, 40)], 1).flatten(0, 1)
    flights = ["a"] * 3 + ["b"] * 3
    bank = Bank(stream, torch.empty(0), flights)
    inputs = observe(bank, encoder, 20)
    scores, prior = replay(model, inputs, flights)
    masked = stream.clone()
    masked[:, 21:] = torch.nan
    other = observe(Bank(masked, torch.ones(1), flights), encoder, 20)
    assert torch.equal(scores, replay(model, other, flights)[0])
    torch.testing.assert_close(scores[[0, 3]], prior.logp[[0, 3]].exp())
    masked[:3] = 0
    masked[5, 1:21] = 42
    altered = observe(Bank(masked, torch.empty(0), flights), encoder, 20)
    torch.testing.assert_close(scores[3:5], replay(model, altered, flights)[0][3:5])


def test_candidate_needs_climbs_and_no_regression() -> None:
    from scripts.transition_trial import passes

    base = dict(
        correct=250,
        climbs=10,
        climbsCorrect=9,
        accuracy=0.9,
        macroRecall=0.95,
        changed=dict(n=10, correct=9),
    )
    scores = {k: {"fixed": base.copy(), "adaptive": base.copy()} for k in ("timing", "control")}
    assert passes(scores, "euroc")
    scores["timing"]["fixed"]["climbs"] = 0
    assert not passes(scores, "euroc")
    scores["timing"]["fixed"]["climbs"] = 10
    scores["control"]["adaptive"]["correct"] = 251
    assert not passes(scores, "euroc")
