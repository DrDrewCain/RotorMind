import pytest
import torch

from scripts.flight_context import Context, windows, update, projected


def test_completed_second_is_visible_once_and_never_before_it_ends():
    torch.manual_seed(2)
    x = torch.randn(8, 174)
    expert = torch.arange(8) % 2
    base, query, key = Context().eval()(x, expert)
    truth = torch.randint(7, (1, 8, 4))
    args = (base[None], query[None], key[None])
    for learned in [True, False]:
        y = update(*args, truth, learned)
        assert torch.equal(y[0, 0], base[0])
        for t in range(1, 9):
            prefix = update(*(a[:, :t] for a in args), truth[:, :t], learned)
            torch.testing.assert_close(y[:, :t], prefix)
        changed = truth.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 7
        other = update(*args, changed, learned)
        assert torch.equal(y[:, :4], other[:, :4])
        assert not torch.equal(y[:, 4], other[:, 4])
        assert not torch.equal(y[0, -1], base[-1])
        # There is no prior forecast for the first observed second.
        changed = truth.clone()
        changed[:, 0] = (changed[:, 0] + 1) % 7
        assert torch.equal(y, update(*args, changed, learned))


def test_training_pairs_require_one_second_and_no_crossing():
    x = torch.randn(800, 6)
    for stride in [1, 20]:
        step = 20 // stride
        series = x[torch.arange(0, 700, step)[:, None] + torch.arange(41)]
        ids = ["a" if i < len(series) // 2 else "b" for i in range(len(series))]
        i = windows(series, ids, stride)
        assert i.shape[1] == 16
        assert torch.all(i.diff() == stride)
        assert all(ids[u[0]] == ids[u[-1]] for u in i)
        series[0, 40, 0] += 1
        with pytest.raises(ValueError, match="clock"):
            windows(series, ids, stride)


def test_force_view_of_hover_and_acceleration_is_finite():
    obs = torch.zeros(1, 11, 10)
    obs[:, :, 8] = 3
    view = projected(obs)
    assert view.shape == (1, 7, 58)
    assert torch.isfinite(view).all()
    assert not view[:, :, :55].count_nonzero()
    obs[:, -1, 0] = 1
    change = projected(obs)
    assert change[0, 1, 43] > 0 and change[0, 2, 43] < 0
    with pytest.raises(ValueError):
        Context()(torch.zeros(2, 174), torch.tensor([2, 1]))


def test_stream_restarts_and_preserves_every_outcome(tmp_path):
    import json
    from scripts.context_replay import issue, run
    from scripts.dynamics_trial import Bank, Dynamics
    from scripts.world_adapter import fingerprint

    torch.manual_seed(11)
    enc = Dynamics().eval()
    models = {k: Context().eval() for k in ("attention", "average")}
    x = torch.randn(501, 6)
    h = x[torch.arange(0, 460, 20)[:, None] + torch.arange(41)]
    ids = ["one"] * len(h) + ["two"] * 4
    b = Bank(torch.cat([h, h[:4]]), torch.empty(0), ids)
    with pytest.raises(ValueError, match="observed"):
        next(issue(b, enc, models))
    stream = list(issue(Bank(b.series[:, :21], b.command, ids), enc, models))
    assert len(stream) == 23
    for t in range(4):
        first, second = stream[t]
        assert first["attention"] == second["attention"]
        assert first["feedback"] == second["feedback"] == (t - 1 if t else None)
    (tmp_path / "lock.json").write_text(
        json.dumps(dict(models={k: dict(hash=fingerprint(m)) for k, m in models.items()}))
    )
    (tmp_path / "audit.json").write_text(json.dumps(dict(new={"demo": {}})))
    run(tmp_path, enc, models, {"demo": b}, False)
    d = json.loads((tmp_path / "results.json").read_text())
    assert not d["passed"]
    assert d["progress"]["n"] == 27 and d["progress"]["updates"] == 25
    assert d["progress"]["tick"] == 23
    assert sum(d["results"]["demo"]["support"]) == 27


def test_context_gate_requires_changes_climbs_coverage_and_improvement():
    from scripts.context_replay import evaluate

    m = dict(
        correct=91,
        accuracy=0.91,
        macroRecall=0.91,
        steady=dict(n=60),
        climbs=10,
        climbsCorrect=9,
        changed=dict(n=40, correct=36),
    )
    scores = {arm: {k: dict(m) for k in ("fixed", "adaptive")} for arm in ("attention", "average")}
    assert evaluate(scores, [1] * 7)
    assert not evaluate(scores, [1] * 6 + [0])
    assert not evaluate(scores, [1] * 7, True)
    scores["attention"]["adaptive"]["climbsCorrect"] = 8
    assert not evaluate(scores, [1] * 7)
    scores["attention"]["adaptive"]["climbsCorrect"] = 9
    scores["average"]["adaptive"]["correct"] = 92
    assert not evaluate(scores, [1] * 7)


def test_climb_loss_preserves_score_rule_and_weights_only_training_errors():
    from scripts.context_trial import cost

    logits = torch.zeros(2, 4, 7, requires_grad=True)
    y = torch.tensor([[3] * 4, [1] * 4])
    plain = cost(logits, y)
    focused = cost(logits, y, climb_weight=6.0)
    torch.testing.assert_close(plain, focused)
    focused.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad[0, :, 3], 6 * logits.grad[1, :, 1])
    with pytest.raises(ValueError):
        cost(logits, y, climb_weight=0.0)


def test_climb_study_requires_both_recall_and_precision():
    from scripts.context_climb import passes

    counts = dict(
        correct=95,
        accuracy=0.95,
        macroRecall=0.94,
        changed=dict(n=30, correct=28),
        steady=dict(n=70),
        climbs=10,
        climbsCorrect=9,
        predictedClimbs=10,
        confusion=torch.eye(7).tolist(),
    )
    pair = {
        arm: {mode: dict(counts) for mode in ("fixed", "adaptive")} for arm in ("climb", "longer")
    }
    assert passes(pair, False)
    pair["climb"]["adaptive"]["predictedClimbs"] = 11
    assert not passes(pair, False)
    pair["climb"]["adaptive"]["predictedClimbs"] = 10
    pair["climb"]["fixed"]["climbsCorrect"] = 8
    assert not passes(pair, False)


def test_continuation_pairs_hold_initialization_and_batches_fixed(monkeypatch, tmp_path):
    from scripts import context_trial as trial
    from scripts.world_adapter import fingerprint

    monkeypatch.setattr(trial, "STEPS", 2)
    monkeypatch.setattr(trial, "EPOCHS", 1)
    torch.manual_seed(58)
    model = Context().eval().requires_grad_(False)
    before = fingerprint(model)
    x = torch.randn(32, 174)
    x[:, :110] *= 0.3
    group = trial.Group(
        x,
        torch.arange(32) % 2,
        torch.randint(7, (32, 4)),
        torch.randint(7, (32, 4)),
        torch.arange(32).view(2, 16),
    )

    def continuation(weight):
        return fingerprint(
            trial.fit([group], "attention", tmp_path, parent=model, climb_weight=weight)
        )

    a = continuation(1.0)
    assert a == continuation(1.0) and a != before
    assert a != continuation(6.0)
    assert fingerprint(model) == before
