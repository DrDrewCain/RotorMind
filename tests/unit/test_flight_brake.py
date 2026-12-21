from pathlib import Path

import pytest
import torch

from scripts.flight_brake import Braking, CONTEXT, WIDTH, choose, memory, supplement
from scripts.flight_lift import Lift
from scripts.compass_flight import turn, turn_ids


def test_turning_memory_is_causal_aligned_and_local_to_each_flight():
    torch.manual_seed(1945)
    v = torch.randn(1401, 3)
    history = v.unfold(0, 21, 1).transpose(1, 2)
    h = history[::20]
    a = memory(h, ["a"] * len(h), 20)
    torch.testing.assert_close(memory(history, ["b"] * len(history), 1)[::20], a)
    for i in (1, 4, 17, 69):
        x = h[max(0, i - 63) : i + 1]
        torch.testing.assert_close(memory(x, ["a"] * len(x), 20)[-1], a[i])
    together = memory(torch.cat([h, h]), ["a"] * len(h) + ["b"] * len(h), 20)
    torch.testing.assert_close(together, torch.cat([a, a]))
    with pytest.raises(ValueError):
        memory(torch.cat([h, h]), ["a"] * (2 * len(h)), 20)
    torch.testing.assert_close(memory(turn(h, 1), ["a"] * len(h), 20)[:, turn_ids(1)], a)


def test_outward_motion_stops_and_reverses_only_after_crossing():
    v = torch.zeros(81, 3)
    v[:41, 0] = 1
    v[41:, 0] = -1
    h = v.unfold(0, 21, 20).transpose(1, 2)
    a = memory(h, ["flight"] * len(h), 20)
    assert a.shape == (4, 7, 3, WIDTH)
    assert a[1, 1, 0, 0] == 0 and a[1, 2, 0, 0] == 2
    assert a[1, 1, 0, 6] == 0 and a[2, 1, 0, 6] == 1
    assert a[2, 2, 0, 6] == 0 and a[2, 1, 0, 7] > 0
    assert not a[:, 0].any()
    assert not choose(a, "blind").any()
    assert not choose(a, "extent")[..., 4:].any()
    assert torch.equal(choose(a, "brake"), a)
    with pytest.raises(ValueError):
        choose(a, "unknown")


def test_all_readers_start_at_airborne_and_only_train_new_parameters():
    parent = Lift().eval()
    h = torch.randn(41, 3).unfold(0, 21, 20).transpose(1, 2)
    x = torch.cat([torch.randn(2, 1013), supplement(h, ["f", "f"], 20)], 1)
    expert = torch.tensor([0, 1])
    out = parent(x[:, :CONTEXT], expert)
    for mode in ("blind", "extent", "brake"):
        net = Braking(parent, mode)
        torch.testing.assert_close(net(x, expert), out)
        assert {k.split(".")[0] for k, p in net.named_parameters() if p.requires_grad} == {
            "braking"
        }
        with pytest.raises(ValueError):
            net(x[:, :-1], expert)


def test_future_motion_cannot_enter_braking_or_prior_and_training_matches_inference():
    from scripts.brake_trial import cost, prepare
    from scripts.dynamics_trial import Bank, Dynamics
    from scripts.harmonic_trial import features

    torch.manual_seed(673)
    series = torch.randn(4, 41, 6)
    series[0::2, :, 0] += 4
    ids = list("abcd")
    encoder = Dynamics().eval()
    parent = Lift().eval()
    original = Bank(series, torch.randn(4, 4, 25), ids)
    batch = prepare(original, 20, encoder, parent)
    changed = series.clone()
    changed[:, 21:] = -changed[:, 21:]
    other = prepare(Bank(changed, -original.command, ids), 20, encoder, parent)
    torch.testing.assert_close(batch.inputs, other.inputs)
    torch.testing.assert_close(batch.logits, other.logits)
    assert not torch.equal(batch.later, other.later)
    assert not torch.equal(batch.outcome, other.outcome)
    h = series[:, :21]
    x, r, w = features(Bank(h, torch.empty(0), ids), encoder, 20)
    obs = torch.cat((x, w.flatten(1), supplement(h[:, :, :3], ids, 20)), 1)
    for mode in ("blind", "extent", "brake"):
        model = Braking(parent, mode)
        with torch.no_grad():
            model.braking[-1].weight.normal_()
        y, loss = cost(mode, model.braking, batch)
        torch.testing.assert_close(y[:, 0], model(obs, r)[0][:, -1])
        loss.backward()
        assert model.braking[-1].weight.grad.abs().sum(1).min() > 0
        assert all(p.grad is None for p in model.lift.parameters())


def test_position_roster_cannot_skip_prior_training_reservations(tmp_path: Path):
    from scripts.public_flight import selection

    with pytest.raises(ValueError, match="earlier training"):
        selection(tmp_path, position_tail=tmp_path / "new.json")
