import numpy as np
import pytest
import torch

from scripts import swarm_field as sf


def test_original_events_and_inclusive_last_target():
    time = np.arange(52, dtype=np.int64) * 100_000_000
    xyz = np.stack((time * 1e-9, time * 0, time * 0), 1)
    w, ages = sf.samples(time, xyz)
    assert w.shape == (3, 5, 9, 3)
    assert torch.equal(w[0, -1], w[1, 0])
    assert torch.equal(w[:, :, :, 0], torch.ones(3, 5, 9))
    assert ages[0].max() == 50_000_000  # 50 ms history offset, never interpolated
    assert ages[:, -1, -1].max() == 0


def test_uneven_clock_uses_elapsed_time_and_no_future_positions():
    time = np.arange(72, dtype=np.int64) * 100_000_000
    time[8::3] += 9_000_000
    xyz = np.stack((time * 1e-9, time * 0, time * 0), 1)
    a, ages = sf.samples(time, xyz)
    xyz[time > 1_200_000_000] += 4
    b, _ = sf.samples(time, xyz)
    assert torch.equal(a[0, 0], b[0, 0])
    assert not torch.equal(a[0, 1], b[0, 1])
    assert ages.min() >= 0
    with pytest.raises(ValueError):
        sf.samples(time[::-1], xyz)


def test_destination_fields_are_never_used(tmp_path):
    f = tmp_path / "s_cf00.csv"
    f.write_text("id,time,px,py,pz,dest_px,dest_py,dest_pz\n0,0.12,1,2,3,nonsense,NaN,inf\n0,0.22,2,3,4,0,0,0\n")
    t, v = sf.read_positions(f)
    assert t.tolist() == [120000000, 220000000]
    assert v.tolist() == [[1, 3, -2], [2, 4, -3]]


def test_guard_rejects_short_native_subset_or_worse_than_natural():
    from scripts.swarm_field import gate
    a = dict(metrics_passed=True, enough_support=True, control=dict(correct=905), adaptive=dict(correct=930))
    b = dict(adaptive=dict(correct=928))
    assert gate(dict(changes=a, natural=b))
    assert not gate(dict(changes=dict(a, enough_support=False), natural=b))
    assert not gate(dict(changes=dict(a, adaptive=dict(correct=908)), natural=b))


def test_swarm_requires_real_tree_and_does_not_count_identical_windows_twice(tmp_path):
    xy = np.arange(300).reshape(100, 3)
    assert len(sf.moving(xy)) == 51
    assert sf.moving(xy) & sf.moving(xy[1:])
    assert not sf.moving(np.zeros((60, 3)))
    with pytest.raises(ValueError, match="240"):
        sf.inventory(tmp_path)
