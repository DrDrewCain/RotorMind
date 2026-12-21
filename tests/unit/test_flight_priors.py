import torch
import pytest

from scripts.flight_priors import log_prior, climb_ranking
from scripts.instrument_motion import Prediction, loss


def test_prior_matches_sampler_not_corpus_sizes():
    a = torch.ones(4, 7, dtype=torch.long)
    b = a.clone() * 10
    a[:, 3] = 8
    b[1, 2] = 20
    counts = torch.stack([a, b])
    prob = log_prior(counts).exp()
    torch.testing.assert_close(prob.sum(1), torch.ones(4))
    assert float(prob[0, 3]) == pytest.approx((8 / 14 + 1 / 7) / 2)
    assert torch.equal(prob[:, 1], prob[:, 2])
    assert prob[1, 2] != prob[0, 2]
    with pytest.raises(ValueError):
        log_prior(counts * 0)


def test_rare_class_competes_with_the_prior_only_inside_training_loss():
    logits = torch.zeros(3, 4, 7, requires_grad=True)
    pred = Prediction(logits, torch.zeros(3, 4, 3), torch.zeros(3, 5))
    vel = torch.zeros(3, 5, 3)
    vel[:, :, 1] = 1
    rpm = torch.zeros(3, 5, 2)
    shift = torch.zeros(4, 7)
    shift[:, 3] = -2
    base = loss(pred, vel, rpm, False)
    biased = loss(pred, vel, rpm, False, shift)
    assert biased > base
    biased.backward()
    assert logits.grad is not None and torch.all(logits.grad[:, :, 3] < 0)
    assert not logits.detach().any()
    with pytest.raises(ValueError):
        loss(pred, vel, rpm, False, shift[0])


def test_climb_ranking_handles_ties_and_no_predictions():
    p = torch.tensor([0.4, 0.4, 0.1, 0.01])
    y = torch.tensor([3, 0, 3, 0])
    m = climb_ranking(p, y)
    assert m["averagePrecision"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert m == climb_ranking(p.flip(0), y.flip(0))
    with pytest.raises(ValueError):
        climb_ranking(p * torch.nan, y)


def test_pass_requires_climb_precision_and_recall_without_regression():
    from scripts.flight_priors import passed

    def sample():
        return dict(
            correct=94,
            accuracy=0.94,
            macroRecall=0.92,
            steady=dict(n=75),
            changed=dict(n=25, correct=23),
            climbs=10,
            climbsCorrect=9,
            predictedClimbs=10,
        )

    result = {
        k: {mode: sample() for mode in ("fixed", "adaptive")}
        for k in ("balanced", "control", "post")
    }
    assert passed(result)
    result["balanced"]["adaptive"]["predictedClimbs"] = 11
    assert not passed(result)
    result["balanced"]["adaptive"] = sample()
    result["balanced"]["fixed"]["climbsCorrect"] = 8
    assert not passed(result)
    result["balanced"]["fixed"] = sample()
    result["post"]["adaptive"]["correct"] = 95
    assert not passed(result)
