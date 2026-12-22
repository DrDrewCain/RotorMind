import pytest
import torch

from scripts.photo_stream import grade
from scripts.photo_screen import identity, similarity


def test_rotated_photograph_cannot_cross_banks() -> None:
    x = torch.rand(7, 16, 32, 3)
    x[3] = torch.roll(x[1], 11, 1)
    corr = similarity(x)
    assert corr.shape == (7, 7)
    assert corr[1, 3].item() == pytest.approx(1, abs=1e-5)
    assert corr[0, 1] < 0.985
    assert identity("Å. B 7") == identity("aB_7")
    with pytest.raises(ValueError):
        similarity(x.fill_(float("nan")))


def test_passing_average_cannot_hide_a_failing_face_or_bank() -> None:
    ok = torch.ones((3, 6, 64), dtype=torch.bool)
    assert grade(ok)["passed"]
    bad = ok.clone()
    bad[:, 5, :8] = False
    assert not grade(bad)["passed"] and grade(bad)["correct"] > 0.9 * ok.numel()
    bad = ok.clone()
    bad[0, :, :7] = False
    assert not grade(bad)["passed"]
    with pytest.raises(ValueError):
        grade(ok[:2])


def test_interval_clusters_all_six_views_from_same_capture() -> None:
    ok = torch.ones((3, 6, 64), dtype=torch.bool)
    ok[:, :, :6] = False
    m = grade(ok)
    assert all(v >= 0.9 for v in m["faces"])
    assert m["interval"][0] < 0.90 and not m["passed"]
    assert grade(ok) == m


def test_locked_stream_rejects_cross_role_copies_and_role_changes() -> None:
    from scripts.photo_screen import POLICY
    from scripts.photo_stream import validate_lock
    from scripts.recorded_words import digest

    rows = [
        dict(pageid=str(i), sha256=str(i), projected=str(i), role="test" if i < 192 else "train")
        for i in range(320)
    ]
    lock = dict(selected=rows, prior=384, maximum_correlation=0.98, policy=digest(POLICY))
    validate_lock(lock)
    for k in ("pageid", "sha256", "projected", "role"):
        last = rows[-1][k]
        rows[-1][k] = rows[0][k]
        with pytest.raises(ValueError):
            validate_lock(lock)
        rows[-1][k] = last
    with pytest.raises(ValueError):
        validate_lock(dict(lock, maximum_correlation=0.985))


def test_pixel_control_only_moves_the_hidden_face() -> None:
    from scripts.photo_controls import shift, edge_only

    cubes = torch.randint(256, (12, 6, 8, 8, 3), dtype=torch.uint8)
    face = 4
    moved, order = shift(cubes, face, 3)
    assert torch.all(order != torch.arange(len(cubes)))
    assert torch.equal(cubes[:, :4], moved[:, :4])
    assert torch.equal(cubes[:, 5], moved[:, 5])
    assert torch.equal(cubes[order, face], moved[:, face])
    assert torch.equal(edge_only(cubes)[face][:, order], edge_only(moved)[face])
    with pytest.raises(ValueError):
        shift(cubes, face, 12)
