import pytest
import torch
from scripts.flight_competition import Competition, beats, margins, mechanisms
from scripts.flight_dynamics import Dynamics
from scripts.inertial_stream import Windows
from scripts.instrument_motion import encode
from scripts.train_flight import directions


def test_pair_winners_match_existing_threshold_and_axis_ties() -> None:
    values = torch.tensor([-0.6, -0.25, -0.249, 0.0, 0.249, 0.25, 0.6])
    v = torch.cartesian_prod(values, values, values)
    order = beats(v)
    assert order.shape == (len(v), 7, 7)
    assert torch.equal(order.long().sum(-1).argmax(-1), directions(v))
    assert (order.long().sum((-1, -2)) == 21).all()
    assert not (order & order.transpose(-1, -2)).any()
    assert torch.equal(margins(v), -margins(v).transpose(-1, -2))
    with pytest.raises(ValueError):
        beats(torch.tensor([[0.0, torch.nan, 0.0]]))


def test_climb_audit_distinguishes_axis_change_from_start_of_ascent() -> None:
    before = torch.tensor(
        [[0.5, 0.3, 0], [0.1, 0.12, 0], [0.8, -0.02, 0], [0.55, 0.4, 0], [0, 0.5, 0], [0, 0, 0]]
    )
    after = torch.tensor(
        [[0.1, 0.29, 0], [0.1, 0.3, 0], [0.1, 0.3, 0], [0.1, 0.8, 0], [0, 0.6, 0], [0, -0.5, 0]]
    )
    m = mechanisms(before, after)
    assert m == dict(
        new=4, rising=3, aboveThreshold=2, verticalOnly=1, horizontalOnly=1, either=1, both=1
    )
    with pytest.raises(ValueError):
        mechanisms(before, after[:1])


def test_comparisons_are_antisymmetric_and_trainable_without_future_inputs() -> None:
    torch.manual_seed(82)
    w = Windows(torch.randn(7, 41, 6), torch.randn(7, 20, 12), torch.zeros(7, 5, 2))
    net = Dynamics().eval()
    x = encode(w, net)
    model = Competition("rotor", 50, supervised=True).eval()
    base, duel = model.compare(x)
    assert duel.shape == (7, 4, 7, 7)
    assert torch.equal(duel, -duel.transpose(-1, -2))
    pred = model(x)
    assert torch.isfinite(pred.logits).all() and not torch.equal(base.logits, pred.logits)
    v = w.series[:, 20::5, :3].clone()
    control = Competition("rotor", 50, supervised=False).eval()
    control.load_state_dict(model.state_dict())
    assert torch.equal(control(x).logits, pred.logits)
    loss = model.training_loss(x, v, w.rpm, True, None)
    assert loss > control.training_loss(x, v, w.rpm, True, None)
    loss.backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in model.pairs.parameters()
    )
    w.series[:, 21:] = torch.nan
    w.rpm[:] = torch.nan
    assert torch.equal(pred.logits, model(encode(w, net)).logits)


def test_mask_check_rejects_outcome_peeking_and_noncausal_predictions() -> None:
    from scripts.inertial_stream import Stream
    from scripts.update_trial import checked_forecasts

    g = Stream(
        Windows(torch.zeros(4, 41, 6), torch.zeros(4, 20, 12), torch.zeros(4, 5, 2)), ["a"] * 4
    )

    def bad(rows: Stream) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        y = rows.data.series.new_full((len(rows.flights),), rows.data.series.shape[1])
        return {"bad": (y, y, y)}

    with pytest.raises(ValueError, match="masking"):
        checked_forecasts(g, bad)

    def delayed(rows: Stream) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        y = rows.data.series.new_full((len(rows.flights),), len(rows.flights))
        return {"bad": (y, y, y)}

    with pytest.raises(ValueError, match="truncation"):
        checked_forecasts(g, delayed)
