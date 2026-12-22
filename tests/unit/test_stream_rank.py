import pytest
import torch
from scripts.stream_rank import context_windows, overlap, folds, Ranker
from scripts.dynamics_trial import Bank


def test_prefixes_do_not_look_past_issuance_or_mix_recordings() -> None:
    seq = torch.arange(81.0).view(-1, 1).expand(-1, 6)
    windows = torch.stack([seq[s : s + 41] for s in (0, 20, 40)])
    bank = Bank(windows, torch.empty(0), ["a", "a", "a"])
    x, valid = context_windows(bank, 20)
    assert x.shape == (3, 4, 21, 6)
    assert not valid[0].any() and valid[1:].all()
    assert x[1, :, -1, 0].tolist() == [40, 35, 30, 25]
    masked = windows.clone()
    masked[:, 21:] = torch.nan
    assert torch.equal(context_windows(bank._replace(series=masked), 20)[0], x)
    reset = bank._replace(flights=["a", "b", "b"])
    assert not context_windows(reset, 20)[1][1].any()
    with pytest.raises(ValueError):
        context_windows(bank._replace(flights=["a", "b", "a"]), 20)


def test_posterior_follows_measured_prefix_and_ignores_path_number() -> None:
    h = torch.zeros(1, 21, 6)
    paths = torch.zeros(1, 4, 8, 4, 3)
    paths[0, :, 4:, :, 0] = 1
    weights = torch.zeros(1, 4, 8)
    valid = torch.ones(1, 3, dtype=torch.bool)
    x = overlap(paths, weights, h, valid)
    assert x.shape == (1, 8, 9)
    assert x[0, 0, 0] > x[0, 4, 0] and x[0, 0, 1] > 0 and x[0, 4, 1] < 0
    paths[:, 1:] = paths[:, 1:].flip(2)
    torch.testing.assert_close(x, overlap(paths, weights, h, valid))
    assert not overlap(paths, weights, h, ~valid).any()


def test_holdout_assignment_groups_physical_recordings() -> None:
    names = ["a/0", "a/0", "a/1", "b", "c", "d", "e"]
    f = folds(names)
    assert f[:3].tolist() == [0] * 3
    assert sorted(set(f.tolist())) == list(range(4))
    with pytest.raises(ValueError):
        folds(["a/0", "b", "c"])


def test_control_cannot_see_differences_in_overlap() -> None:
    x = torch.randn(4, 8, 40)
    m = Ranker(False).eval()
    a = m(x)
    x[:, :, -9:] += 2
    torch.testing.assert_close(a, m(x))


def test_real_generator_prefix_and_scoring_agree_with_future_removed() -> None:
    from scripts.stream_rank import propose, sample, scores
    from scripts.velocity_mixture import Mixture, encode
    from scripts.flight_dynamics import Dynamics

    torch.manual_seed(7141)
    seq = torch.randn(101, 6)
    windows = torch.stack([seq[k : k + 41] for k in [0, 20, 40, 60]])
    gen = Mixture().eval()
    net = Dynamics().eval()
    b = Bank(windows, torch.zeros(4, 4, 25), ["a"] * 4)
    p = propose(b, net, gen, 20)
    dense = Bank(seq.unfold(0, 41, 1).transpose(1, 2), torch.empty(0), ["b"] * 61)
    q = propose(dense, net, gen, 1)
    torch.testing.assert_close(q.x[::20], p.x, atol=1e-5, rtol=1e-4)
    assert not p.x[0, :, -9:].any()
    bare = gen(*encode(b, net, True))
    ranker = Ranker(True)
    final = ranker.scorer[-1]
    assert isinstance(final, torch.nn.Linear)
    torch.nn.init.zeros_(final.weight)
    torch.testing.assert_close(scores(ranker, sample(p, b))[0], bare.logp[:, -1])
    masked = b.series.clone()
    masked[:, 21:] = torch.nan
    e = propose(Bank(masked, torch.empty(0), b.flights), net, gen, 20)
    assert all(torch.equal(a, c) for a, c in zip(p, e, strict=True))
    before = propose(Bank(masked[:2], torch.empty(0), b.flights[:2]), net, gen, 20)
    torch.testing.assert_close(before.x, p.x[:2])
