import numpy as np
import pytest

from scripts.scene_memory import VoxelMemory, describe, checked_frames


def wall():
    y, z = np.meshgrid(np.arange(-0.75, 0.8, 0.13), np.arange(-0.75, 0.8, 0.13))
    return np.stack([np.full(y.size, 1.0), y.flat, z.flat], 1)


def test_one_frame_cannot_establish_a_wall_and_memory_expires():
    history = VoxelMemory()
    pts = wall()
    history.observe(0, pts)
    assert not len(history.confirmed(0))
    history.observe(50, pts)
    assert len(history.confirmed(50)) > 8
    history.observe(100, np.empty((0, 3)))
    assert len(history.confirmed(100)) > 8
    assert not len(history.confirmed(2500))
    with pytest.raises(ValueError):
        history.observe(50, pts)


def test_motion_changes_clearance_and_no_ghost_wall_across_reset():
    history = VoxelMemory()
    history.observe(150, wall())
    history.observe(200, wall())
    cloud = history.confirmed(200)
    old = describe(cloud, np.zeros(3))
    assert old[1].sum() > old[2].sum()
    moved = describe(cloud, np.array([2.0, 0.0, 0.0]))
    assert moved[1].sum() < moved[2].sum()
    assert not describe(VoxelMemory().confirmed(0), np.zeros(3)).any()
    with pytest.raises(ValueError):
        history.confirmed(199)


def test_exposures_exclude_repeats_and_future():
    frames = [[150, 1], [200, 2]]
    checked_frames(frames)
    for bad in (frames[::-1], frames + [[201, 2]], frames + [[200, 3]]):
        with pytest.raises(ValueError):
            checked_frames(bad)
    state = VoxelMemory()
    with pytest.raises(ValueError):
        state.observe(150, np.full((2, 3), np.nan))


def test_scene_ablations_isolate_the_two_sources():
    import torch
    from scripts.scene_trial import channels

    features = torch.ones(3, 2, 7, 12)
    features[:, 1] *= 2
    assert not channels(features, "control").any()
    a = channels(features, "recent")
    b = channels(features, "memory")
    assert torch.equal(a[:, :, :12], b[:, :, :12]) and (a[:, :, :12] == 1).all()
    assert not a[:, :, 12:].any() and (b[:, :, 12:] == 2).all()
    assert torch.equal(features[:, 1], b[:, :, 12:])
    with pytest.raises(ValueError):
        channels(features, "missing")
