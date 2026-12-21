import pytest
import torch

from scripts.flight_alternatives import redistribute, alternative_cost


def test_reorder_competitors_preserves_change_mass_at_every_horizon():
    torch.manual_seed(910)
    base = torch.randn(8, 4, 7)
    now = torch.arange(8) % 7
    delta = torch.randn_like(base)
    idx = now[:, None, None].expand(-1, 4, 1)
    out = redistribute(base, delta, now)
    torch.testing.assert_close(out.gather(2, idx), base.gather(2, idx))
    torch.testing.assert_close(out.softmax(2).gather(2, idx), base.softmax(2).gather(2, idx))
    torch.testing.assert_close(redistribute(base, torch.zeros_like(base), now), base)
    torch.testing.assert_close(redistribute(base, delta.scatter(2, idx, 1e3), now), out)
    assert not torch.allclose(out, base)
    with pytest.raises(ValueError):
        redistribute(base, delta, now + 1)


def test_cost_only_updates_alternatives_at_changed_steps():
    obs = torch.tensor([1, 4])
    future = obs[:, None].expand(-1, 4).clone()
    base = torch.zeros(2, 4, 7, requires_grad=True)
    loss = alternative_cost(base, obs, future)
    assert loss.item() == 0 and loss.requires_grad
    future[0, -1] = 2
    loss = alternative_cost(base, obs, future)
    loss.backward()
    grad = base.grad
    assert grad is not None
    assert grad[0, -1, 1] == 0 and grad[0, -1, 2] < 0
    assert not grad[1].any() and not grad[0, :3].any()
    assert grad.isfinite().all()


@torch.inference_mode()
def test_ranker_preserves_quarter_turns_and_normalized_stay_probability():
    from scripts.compass_flight import Compass, compass_inputs, turn, turn_ids
    from scripts.flight_alternatives import Alternatives
    from scripts.flight_dynamics import Dynamics
    from scripts.train_flight import directions

    torch.manual_seed(914)
    h = torch.randn(9, 21, 6)
    h[:, :, 3:] = torch.nn.functional.normalize(h[:, :, 3:], dim=-1)
    h[0, -1, :3] = 0
    enc = Dynamics().eval()
    base = Compass(True).eval()
    model = Alternatives().eval()
    model.load_state_dict({**model.state_dict(), **base.state_dict()})
    inputs = compass_inputs(h, enc)
    logits = base(*inputs)[0]
    torch.testing.assert_close(model(*inputs)[0], logits)
    model.rank[-1].weight.normal_(std=0.03)
    adjusted = model(*inputs)[0]
    now = directions(h[:, -1, :3])[:, None, None].expand(-1, 4, 1)
    torch.testing.assert_close(
        logits.softmax(-1).gather(2, now), adjusted.softmax(-1).gather(2, now)
    )
    for i in range(1, 4):
        rotated = turn(h.reshape(-1, 3), i).reshape_as(h)
        value = model(*compass_inputs(rotated, enc))[0]
        torch.testing.assert_close(value[:, :, turn_ids(i)], adjusted, atol=1e-5, rtol=1e-5)
