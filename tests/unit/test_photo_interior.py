from copy import deepcopy

import pytest
import torch

from scripts.photo_interior import compare, crop, fit, head, predict, resize, shadow
from scripts.world_adapter import fingerprint


def photos():
    return torch.randint(
        256, (6, 6, 64, 64, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(3)
    )


def test_interior_never_samples_omitted_pixels():
    cubes = photos()
    inner = crop(cubes)
    assert inner.shape == (6, 6, 48, 48, 3)
    other = torch.zeros_like(cubes)
    other[:, :, 8:56, 8:56] = inner
    assert torch.equal(resize(crop(other)), resize(inner))
    assert torch.equal(compare(other), compare(cubes))
    assert torch.equal(resize(inner)[:, :, 0, -1], cubes[:, :, 8, 55])
    for bad in (inner, cubes.float(), cubes[:, :5]):
        with pytest.raises(ValueError):
            crop(bad)


def test_scores_follow_candidates_without_seeing_the_hidden_view():
    cubes = photos()
    x = compare(cubes)
    order = torch.tensor([2, 4, 0, 5, 1, 3])
    net = head(x)
    for face in (0, 4, 5):
        moved = cubes.clone()
        moved[:, face] = cubes[order, face]
        after = compare(moved)
        torch.testing.assert_close(after[face], x[face][:, order])
        torch.testing.assert_close(predict(net, after)[face], predict(net, x)[face][:, order])
    repeated = cubes[:1].expand_as(cubes).clone()
    logits = predict(net, compare(repeated))
    assert (logits == logits[:, :, :1]).all()


def test_feedback_is_scoped_and_reproducible():
    x = compare(photos())
    net = head(x)
    start = fingerprint(net)
    events = list(fit(net, [x], 2, 0.003))
    assert events[-1]["hash"] != start
    fixed = deepcopy(net)
    first = shadow(net, x)
    assert first == shadow(fixed, x)
    assert fingerprint(net) == first["after"] != first["before"] == events[-1]["hash"]


def test_timing_and_isolation_of_feedback(tmp_path):
    from scripts.interior_trial import evaluate

    gen = torch.Generator().manual_seed(834)
    samples = [torch.randn(6, 64, 64, 2, generator=gen) for _ in range(5)]
    net = head(samples[0])
    initial = fingerprint(net)
    first = evaluate(tmp_path, net, samples[:3], samples[3:], 1)
    other = evaluate(tmp_path, net, samples[:3], [-x for x in samples[3:]], 2)
    assert first["events"][0]["before"] == initial == fingerprint(net)
    assert first["events"][1]["before"] == first["events"][0]["after"]
    assert first["decisions"]["fixed"] == other["decisions"]["fixed"]
    assert (
        first["decisions"]["adaptive"][0]
        == other["decisions"]["adaptive"][0]
        == first["decisions"]["fixed"][0]
    )
    assert first["events"] != other["events"]
    with pytest.raises(ValueError):
        evaluate(tmp_path, net, samples[:2], samples[3:], 3)


def test_training_collection_splits_into_two_banks(monkeypatch):
    from scripts import interior_trial

    monkeypatch.setattr(interior_trial, "compare", lambda batch: batch.clone())
    src = torch.arange(128)
    a, b = interior_trial.warmup(src)
    assert len(a) == len(b) == 64
    assert torch.equal(torch.cat([a, b]), src)
    with pytest.raises(ValueError):
        interior_trial.warmup(src[:64])
