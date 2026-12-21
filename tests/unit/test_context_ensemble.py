import pytest
import torch

from scripts.context_ensemble import agree


def test_disagreement_abstains_and_votes_are_order_independent() -> None:
    paths = torch.tensor([[1, 0, 2, 0, 0], [0, 0, 2, 1, 0], [0, 0, 0, 1, 4], [0, 0, 2, 2, 4]])
    assert agree(paths).tolist() == [1, 0, 2, 0, 4]
    assert torch.equal(agree(paths), agree(paths.flip(0)))


def test_unsafe_or_missing_votes_rejected() -> None:
    for x in [torch.tensor([1, 1, 1, 1]), torch.zeros((4, 5)), torch.ones((3, 2), dtype=torch.long),
              torch.full((4, 2), -1), torch.full((4, 1), 11)]:
        with pytest.raises(ValueError):
            agree(x)
