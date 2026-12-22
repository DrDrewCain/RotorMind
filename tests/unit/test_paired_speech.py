import pytest
import torch

from scripts.paired_speech import choose, crop, trim


def test_reject_ambiguous_or_repeated_targets() -> None:
    labels = [["resume", 12000, 19000], ["red", 200, 3500]]
    for s in ("red on his resume", "the red resume of", "resume then resume red"):
        assert choose(dict(text=s, labels=labels), 25000) == ("red", 200, 3500)
    s = "red light then resume"
    assert choose(dict(text=s, labels=labels), 25000) == ("resume", 12000, 19000)
    with pytest.raises(ValueError):
        choose(dict(text=s, labels=labels), 18999)


def test_contiguous_views_from_same_speaker() -> None:
    waveform = torch.arange(120000)
    pair = crop(waveform, 51000, 57000)
    assert pair is not None
    single, context = pair
    assert torch.equal(single, waveform[50600:57400])
    assert torch.equal(context, waveform[19000:89000])
    assert crop(waveform[:12000], 3000, 11000) is None
    longest = crop(waveform, 45000, 69000)
    assert longest is not None and len(longest[1]) == 80000


def test_only_remove_external_silence() -> None:
    x = torch.zeros(35000)
    x[5000:7200] = 1
    x[23000:28000] = -1
    segment = trim(x)
    assert 26200 <= len(segment) < len(x)
    assert (segment == 1).sum() == 2200 and (segment == -1).sum() == 5000
    assert torch.equal(trim(x[:3000]), x[:3000])
    with pytest.raises(ValueError):
        trim(torch.full((2000,), torch.nan))


def test_bounded_parquet_reads() -> None:
    from scripts.fetch_paired_speech import Remote

    src = Remote("test", 24)
    src.offset, src.cache = 10, b"abcd"
    assert src.seek(10) == 10 and src.read(3) == b"abc"
    assert src.seek(-1, 1) == 12 and src.read(2) == b"cd"
    assert src.seek(0, 2) == 24 and src.read(1) == b""
    with pytest.raises(ValueError):
        src.seek(-1)
    src.seek(0)
    with pytest.raises(ValueError):
        src.read()
