import pytest
import torch

from scripts.ctc_probe import isolated


def test_recognize_only_isolated_words() -> None:
    chars = tuple("-|STOPRESUMIYC")
    for word, expected in (("SS-TTOP|", 1), ("-|RESUME|", 2), ("RESUME|MUSIC", 0),
                           ("|ST|OP", 0), ("|---|", 0), ("STO", 0)):
        logits = torch.tensor([[10.0 * (ch == n) for n in chars] for ch in word])
        assert isolated(logits, chars) == expected
        assert isolated(logits * 0.05, chars) == 0


def test_reject_nonfinite_acoustics() -> None:
    with pytest.raises(ValueError):
        isolated(torch.full((6, 2), torch.nan), ("-", "|"))
