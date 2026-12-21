import pytest
import torch

from scripts.photo_assignment import assign, centre, combine


def test_global_optimum_can_correct_duplicate_greedy_choices():
    logits = torch.tensor([[2.0, 1.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    assert assign(logits).tolist() == [1, 0, 2]
    order = torch.tensor([2, 0, 1])
    assert torch.equal(order[assign(logits[:, order])], assign(logits))


def test_drop_only_ambiguous_rows_in_tied_optimum():
    assert assign(torch.ones(3, 3)).tolist() == [-1] * 3
    scores = torch.tensor([[4.0, 2.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
    assert assign(scores).tolist() == [-1, -1, 2]
    with pytest.raises(ValueError):
        assign(torch.ones(3, 2))
    with pytest.raises(ValueError):
        assign(torch.full((2, 2), torch.nan))


def test_equal_weight_combination_is_blind_to_marginal_bias_and_scale():
    scores = torch.randn(6, 5, 5, dtype=torch.float64)
    offset = scores * 3 + torch.rand(6, 1, 5) + torch.rand(6, 5, 1)
    torch.testing.assert_close(centre(offset), centre(scores))
    assert torch.equal(centre(torch.ones_like(scores)), torch.zeros_like(scores))
    result = combine(scores, offset)
    perm = torch.tensor([4, 3, 1, 2, 0])
    torch.testing.assert_close(combine(scores[:, :, perm], offset[:, :, perm]), result[:, :, perm])
