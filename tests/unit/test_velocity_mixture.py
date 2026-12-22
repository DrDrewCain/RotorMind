import torch
import pytest
from scripts.velocity_mixture import frame, Mixture, probabilities, objective
from scripts.train_flight import directions


def test_heading_normalizes_travel_but_keeps_vertical_and_rest() -> None:
    v = torch.zeros(3, 21, 3)
    v[0, :, 2] = 1.0
    v[1, :, 0] = -1.0
    v[:, :, 1] = 0.4
    r = frame(v, True)
    local = v @ r
    torch.testing.assert_close(local[:2, :, 0], torch.ones(2, 21))
    torch.testing.assert_close(local[:, :, 1], v[:, :, 1])
    torch.testing.assert_close(local @ r.transpose(1, 2), v)
    torch.testing.assert_close(r[2], torch.eye(3))
    with pytest.raises(ValueError):
        frame(torch.rand(2, 22, 3), True)


def test_identical_paths_match_physical_labels_including_hold() -> None:
    v = torch.cat([torch.zeros(1, 3), torch.eye(3), -torch.eye(3)])
    logp = probabilities(v[:, None, None].expand(-1, 8, 4, -1), torch.rand(7, 8))
    torch.testing.assert_close(logp.exp().sum(2), torch.ones(7, 4))
    assert torch.equal(logp[:, -1].argmax(1), directions(v))


def test_mixture_is_differentiable_with_one_or_two_active_experts() -> None:
    for ids in (torch.zeros(5, dtype=torch.long), torch.arange(5) % 2):
        m = Mixture()
        obs = torch.randn(5, 21, 3)
        p = m(torch.randn(5, 174), ids, obs[:, -1], frame(obs, True))
        loss = objective(p, obs[:, -1], torch.rand(5, 4, 3))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)
