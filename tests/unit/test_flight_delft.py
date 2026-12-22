import numpy as np
import pytest
import torch
from scripts.flight_delft import motion, clips, dataset, summarize


def track():
    time = np.arange(801) * 12_500_000
    t = time * 1e-9
    return np.stack([time, t, -0.5 * t, 0.25 * t, t * 0, t * 0, t * 0, t * 0 + 1], axis=1)


def test_measured_time_velocity_and_vertical_axis():
    rows = track()
    samples = motion(rows)
    torch.testing.assert_close(
        samples, torch.tensor([1.0, -0.5, 0.25, 0.0, 1.0, 0.0]).expand_as(samples)
    )
    assert len(samples) == 191
    assert torch.equal(motion(rows[:401]), samples[:91])
    assert torch.equal(motion(rows * np.array([1] * 4 + [-1] * 4)), samples)


def test_gaps_tracking_jumps_and_orientation_flips_reset_history():
    for col, offset in [(0, 10**8), (2, 2.0)]:
        x = track()
        x[401:, col] += offset
        parts = clips(x)
        assert len(parts) == 2
        for part in parts:
            assert part.shape[1:] == (41, 6)
            assert torch.equal(part[:-1, 1:], part[1:, :-1])
            assert part.abs().max() <= 1.01
    x = track()
    x[401:, 6:] = [1, 0]
    assert len(clips(x)) == 2


def test_reject_corrupt_poses_and_clock():
    for col, bad in [(0, 0), (2, float("nan")), (7, 0.0)]:
        x = track()
        x[1, col] = bad
        with pytest.raises(ValueError):
            clips(x)


def test_changed_archive_is_rejected_before_training(tmp_path):
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError):
        dataset(tmp_path, "bad", [])


def test_climb_starts_exclude_already_upward_velocity():
    x = torch.zeros(4, 41, 6)
    x[:3, -1, 1] = 1.0
    x[0, 20, 1] = 1.0
    x[1, 25, 1] = 1.0
    s = summarize(x)
    assert (s["rows"], s["changes"], s["climbs"], s["starts"], s["lateStarts"]) == (4, 2, 3, 2, 1)


def test_tracking_freeze_splits_but_single_repeated_pose_does_not():
    x = track()
    x[300, 1:] = x[299, 1:]
    assert len(clips(x)) == 1
    x[400:501, 1:] = x[400, 1:]
    x[501:, 1:4] -= track()[500, 1:4] - x[400, 1:4]
    sections = clips(x)
    assert len(sections) == 2
    assert all((s[:, :, 0] > 0.95).all() for s in sections)


def test_stratification_draws_measured_late_early_and_steady_windows_only():
    from scripts.delft_trial import stratify

    x = torch.zeros(12, 41, 6)
    x[:8, -1, 1] = 1
    x[4:8, 25, 1] = 1
    idx = stratify(x)
    assert torch.equal(idx, stratify(x))
    assert len(idx) == 12
    assert ((idx >= 0) & (idx < 12)).all()
    assert int((idx < 4).sum()) == 6
    assert int((idx >= 8).sum()) == 3
    with pytest.raises(ValueError):
        stratify(x[:8])


def test_archive_selection_is_pinned_before_writing(tmp_path):
    from zipfile import ZipFile
    from scripts.prepare_delft import prepare

    archive = tmp_path / "dataset.zip"
    with ZipFile(archive, "w") as z:
        for i in range(192):
            z.writestr(f"dataset/{i}/optitrack.csv", b"wrong")
    with pytest.raises(ValueError, match="selection"):
        prepare(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_quarter_replaces_exactly_one_quarter_with_paired_real_windows():
    from scripts.delft_trial import quarter

    old = torch.arange(128)
    new = torch.arange(128, 256)
    mix = quarter(old, new)
    assert torch.equal(mix, quarter(old, new))
    assert torch.equal(old, torch.arange(128))
    assert int((mix == new).sum()) == 32
    assert int((mix == old).sum()) == 96
    with pytest.raises(ValueError):
        quarter(old[:-1], new)
    with pytest.raises(ValueError):
        quarter(old[:-1], new[:-1])
