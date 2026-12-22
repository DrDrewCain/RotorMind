import pytest
import torch

from scripts.flight_revision import (
    Revision,
    distribution,
    forecast,
    lead_histories,
    objective,
    shifted,
    signals,
)


def test_teacher_clocks_never_include_the_endpoint():
    samples = torch.arange(41.0).view(1, 41, 1).expand(3, -1, 6).clone()
    samples[:, 36:] = torch.nan
    early, late = lead_histories(samples)
    assert early.shape == late.shape == (3, 21, 6)
    assert early[0, :, 0].tolist() == list(range(10, 31))
    assert late[0, :, 0].tolist() == list(range(15, 36))
    with pytest.raises(ValueError):
        lead_histories(samples[:, :21])


def test_teacher_predicts_one_common_endpoint():
    base = torch.zeros(2, 7)
    teacher = torch.zeros(2, 2, 7)
    teacher[0, 0, 1] = 1.4
    teacher[0, 0, 2] = -1.4
    teacher[1, 1, 3] = 15
    p = distribution(teacher, base)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 2, 7))
    assert (p >= 0).all()
    torch.testing.assert_close(distribution(teacher + 6, base - 3), p)
    move = (p * torch.tensor([-6.0, -2.0, 0.0, 2.0, 6.0])).sum(-1)
    torch.testing.assert_close(move[0], teacher[0])
    assert move[1, 1, 3] == 6
    with pytest.raises(ValueError):
        distribution(teacher[:, :1], base)


def test_shift_stays_in_recording_and_masks_short_segments():
    idx, ok = shifted(["a"] * 5 + ["b"] * 4 + ["c"], 20)
    assert idx.tolist() == [2, 3, 4, 0, 1, 7, 8, 5, 6, 9]
    assert ok.tolist() == [True] * 9 + [False]
    j, m = shifted(["a"] * 79 + ["b"] * 80, 1)
    assert not m[:79].any() and m[79:].all()
    assert ((j[m] - torch.arange(len(j))[m]).abs() >= 40).all()
    with pytest.raises(ValueError):
        shifted(["a", "b", "a"], 20)


def test_revision_starts_neutral_and_does_not_use_teacher_in_inference():
    torch.manual_seed(2)
    m = Revision().eval()
    x = torch.randn(4, 1013)
    expert = torch.tensor([1, 1, 0, 1])
    with torch.no_grad():
        prior, q, k, z = super(Revision, m).estimate(x, expert)
        actual = m.estimate(x, expert)
        for a, b in zip(actual, (prior, q, k, z), strict=True):
            torch.testing.assert_close(a, b)
        with pytest.raises(ValueError):
            m.estimate(torch.randn(4, 1014), expert)
        obs = signals(x, prior)
    logits = m.revision(obs)
    new = forecast(prior, logits)
    assert torch.equal(new[:, :3], prior[:, :3])
    targets = torch.randint(7, (4,))
    evidence = torch.randn(4, 2, 7)
    mask = torch.tensor([True, False, True, True])
    loss = objective(new, logits, targets, evidence, prior[:, -1], mask)
    changed = evidence.clone()
    changed[1] = 77
    assert torch.equal(loss, objective(new, logits, targets, changed, prior[:, -1], mask))
    masked = objective(new, logits, targets, evidence, prior[:, -1], ~mask)
    g1 = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(masked, logits, retain_graph=True)[0]
    assert not torch.equal(g1, g2)
    loss.backward()
    assert m.revision[-1].weight.grad.abs().sum() > 0


def test_only_the_resolved_target_affects_the_control():
    torch.manual_seed(5)
    x = torch.randn(4, 4, 7)
    label = torch.randint(7, (4,))
    votes = torch.randn(4, 7, 10)
    scores = forecast(x, votes)
    assert (scores[:, -1] - x[:, -1]).abs().max() <= 6
    teacher = torch.randn(4, 2, 7)
    valid = torch.zeros(4, dtype=torch.bool)
    loss = objective(scores, votes, label, teacher, x[:, -1], valid)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(scores[:, -1], label))
    assert loss < objective(scores, votes, label, teacher, x[:, -1], ~valid)
    with pytest.raises(ValueError):
        forecast(x, votes[:, :, :8])


def test_diagnostic_separates_first_entry_from_last_change():
    from scripts.revision_trial import late_groups

    series = torch.zeros(4, 41, 6)
    series[0, 30:, 1] = 0.6
    series[1, 31:, 1] = 0.6
    series[2, 24, 1] = 0.6
    series[2, 40, 1] = 0.6
    trace = [dict(now=0, actual=3 if i < 3 else 0, adaptive=3, fixed=0) for i in range(4)]
    scores = late_groups(series, trace)
    assert scores["early"] == dict(n=2, fixed=0, adaptive=2)
    assert scores["late"] == scores["lateClimb"] == dict(n=1, fixed=0, adaptive=1)
    with pytest.raises(ValueError):
        late_groups(series, trace[::-1])


def test_absent_support_cannot_pass_even_at_perfect_accuracy():
    from scripts.revision_trial import passes

    import copy

    metrics = dict(
        n=1000,
        correct=1000,
        accuracy=1.0,
        macroRecall=1.0,
        steady={"n": 800},
        changed=dict(n=200, correct=200),
        climbs=100,
        climbsCorrect=100,
        predictedClimbs=100,
        confusion=torch.eye(7).tolist(),
    )
    score = dict(fixed=metrics, adaptive=metrics, intervals=dict(fixed=[1, 1], adaptive=[1, 1]))
    scores = {k: copy.deepcopy(score) for k in ("phase", "aligned", "outcome", "shifted")}
    climbs = dict(aligned={k: dict(start=dict(n=10, correct=10)) for k in ("fixed", "adaptive")})
    assert passes("transfer", scores, climbs, 10)
    assert not passes("transfer", scores, climbs, 9)
    climbs["aligned"]["adaptive"]["start"] = dict(n=0, correct=0)
    assert not passes("euroc", scores, climbs, 10)
