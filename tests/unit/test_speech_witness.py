import pytest
import torch
from scripts.speech_witness import witness


def test_confirmation_can_only_suppress_an_order():
    for k in range(11):
        primary = torch.arange(11)
        support = torch.full_like(primary, k)
        got = witness(primary, support, support.clamp_max(4), support.clamp_max(4), torch.ones(11))
        assert ((got == 0) | (got == primary)).all()
        assert got[0] == 0
        assert not got[5:].any()


def test_isolated_words_and_full_phrases_are_distinct():
    p = torch.tensor([1, 2, 3, 4, 5, 6, 4, 1, 3])
    direct = torch.tensor([0, 2, 3, 4, 5, 7, 4, 1, 3])
    end = torch.tensor([1, 0, 3, 0, 0, 0, 0, 2, 0])
    word = torch.tensor([0, 1, 0, 4, 0, 0, 0, 0, 0])
    single = torch.tensor([0.99, 0.95, 0.95, 0.98, 0.03, 0.05, 0.06, 0.99, 0.5])
    assert witness(p, direct, end, word, single).tolist() == [1, 0, 0, 4, 5, 0, 4, 0, 0]
    with pytest.raises(ValueError):
        witness(p, direct, end, word, torch.full((9,), torch.nan))
    with pytest.raises(ValueError):
        witness(p, direct, end + 10, word, single)
    with pytest.raises(ValueError):
        witness(p, direct.float(), end, word, single)
