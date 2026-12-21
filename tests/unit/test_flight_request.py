import numpy as np
import pytest
import torch

from scripts.flight_request import Movement, auxiliary, classify, joint, requests, rotate
from scripts.train_flight import directions


def test_requests_have_one_sided_freshness_and_no_backfill():
    t = np.array([100, 200, 300, 400], dtype=np.int64)
    v = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0], [1, 0, np.nan]])
    a = np.array([0, 100, 199, 200, 299, 300, 400, 500], dtype=np.int64)
    assert requests(t, v, a).tolist() == [-1, 1, 1, 3, 3, 6, -1, -1]
    assert requests(t[:1], v[:1], np.array([250099, 250100])).tolist() == [1, -1]
    assert requests(t[:0], v[:0], a).tolist() == [-1] * len(a)
    with pytest.raises(ValueError):
        requests(t[::-1], v, a)


def test_shift_preserves_known_labels_and_never_leaves_the_flight():
    y = torch.tensor([1, 2, -1, 3, 4, 5, 6, 6, 6])
    changed, valid = rotate(y, ["a"] * 6 + ["b"] * 3)
    assert valid.tolist() == [True, True, False, True, True, True, False, False, False]
    assert sorted(changed[valid].tolist()) == [1, 2, 3, 4, 5]
    assert not (y[valid] == changed[valid]).any()


def test_marginal_forecast_uses_motion_not_reference_labels():
    x = torch.randn(9, 7, 106)
    base = torch.randn(9, 4, 7)
    net = Movement()
    z = net.switch(x)
    probs, controller = joint(base, z)
    torch.testing.assert_close(probs.softmax(-1), base.softmax(-1))
    assert controller.shape == (9, 7)
    logits = torch.randn_like(z)
    pred, c = joint(base, logits)
    assert not torch.allclose(pred[:, -1], base[:, -1])
    torch.testing.assert_close(pred[:, :3], base[:, :3])
    y = directions(torch.randn(9, 3))
    loss = auxiliary(probs, controller, y, torch.full((9,), -1), torch.zeros(9, dtype=torch.bool))
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(base[:, -1], y))
    auxiliary(probs, controller, y, y, torch.ones(9, dtype=torch.bool)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.switch.parameters())


def test_misses_include_unobserved_requests_and_timing_boundaries():
    r = torch.ones(6, 21, dtype=torch.long)
    r[0, 0] = 3
    r[1, 10] = 3
    r[2, 11:] = 3
    r[4, 3] = -1
    now = torch.ones(6, dtype=torch.long)
    future = torch.tensor([3, 3, 3, 3, 3, 1])
    m = classify(r, now, future)
    assert [k for k, v in m.items() if v[0]] == ["at_issue"]
    assert m["early"][1] and m["late"][2] and m["never"][3] and m["missing"][4] and m["steady"][5]
    assert (torch.stack(list(m.values())).sum(0) == 1).all()


def test_cluster_error_contrast_resamples_whole_aircraft():
    from scripts.request_audit import difference

    paths = torch.ones(9, 21, dtype=torch.long)
    paths[::2, 7] = 2
    paths[-1, -1] = -1
    missed = torch.arange(9) % 2 == 0
    stats = difference(paths, missed, ["abc/0", "abc/1"] * 2 + ["def/0"] * 5)
    assert stats["groups"] == 2
    assert stats["constant"] == [0, 4]
    assert stats["switched"] == [4, 4]
    assert stats["missing"] == [1, 1]
    assert stats["delta"] == 1.0
    assert stats["interval"] == [1.0, 1.0]
    masked = difference(paths * 0, missed, ["abc/0"] * 9)
    assert masked["delta"] is None and masked["interval"] is None


def test_controller_archive_keeps_only_velocity_and_relative_clock(tmp_path):
    from scripts.public_flight import save_reference
    from scripts.recorded_words import digest

    t = np.array([100_000_000, 100_025_000], dtype=np.uint64)
    record = {
        "timestamp": t,
        "velocity[0]": np.zeros(2),
        "velocity[1]": np.ones(2),
        "velocity[2]": np.array([1.0, np.nan]),
        "position[0]": np.ones(2),
    }
    dest = tmp_path / "request.npz"
    assert not save_reference(dest, {}, int(t[0]))
    assert not save_reference(dest, dict(record, timestamp=t[::-1]), int(t[0]))
    assert not dest.exists()
    assert save_reference(dest, record, int(t[0])) == dict(reference=digest(dest))
    with np.load(dest, allow_pickle=False) as data:
        assert set(data.files) == {"t", "v"}
        assert data["t"].tolist() == [0, 25000]
        assert np.isnan(data["v"][1, 2])
    with pytest.raises(FileExistsError):
        save_reference(dest, record, int(t[0]))
