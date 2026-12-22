import pytest
import torch

from scripts.keyword_alignment import align, online


def test_warp_is_banded_and_symmetric():
    clips = torch.eye(8)[
        torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 1, 2, 3, 4, 5, 7], [7, 6, 5, 4, 3, 2, 1, 0]])
    ]
    d = align(clips, 2)
    torch.testing.assert_close(d, d.T)
    assert not d.diagonal().any()
    assert 0 < d[0, 1] < d[0, 2] and d[0, 1] < align(clips, 0)[0, 1]
    with pytest.raises(ValueError):
        align(clips, -1)


def test_prequential_voting_is_causal():
    later = torch.tensor([1, 1, 2, 0])
    d = torch.zeros(4, 4)
    logits = torch.zeros(4, 11)
    logits[:, 0] = 7
    p = online(logits, d, later, 24, 0.4)
    torch.testing.assert_close(p[0], logits[0].softmax(0))
    assert p[1, 1] > 0.99
    later[2:] = 1
    d[3] = d[:, 3] = 1
    torch.testing.assert_close(p[:3], online(logits, d, later, 24, 0.4)[:3])
    with pytest.raises(ValueError):
        online(logits, d, later + 11, 24, 0.4)


def test_experts_only_use_prior_feedback_and_conflicting_orders_abstain():
    from scripts.keyword_routing import route

    a = [1, 1, 1, 1, 2, 2, 2, 1, 1]
    b = [0, 0, 0, 2, 1, 0, 0, 0, 0]
    y = [1, 1, 1, 1, 2, 2, 2, 0, 1]
    p = route(a, b, y)
    assert p == [0, 1, 1, 0, 0, 2, 2, 1, 1]
    y[1:] = [0] * 8
    assert route(a, b, y)[:2] == p[:2]
    assert route([1], [0], [1]) == [0]
    with pytest.raises(ValueError):
        route([1], [0], [15])
