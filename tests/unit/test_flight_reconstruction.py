import pytest
import torch
from scripts.flight_reconstruction import impulse_curve, observed


def test_integrates_only_elapsed_samples_and_bias_from_prior_intervals() -> None:
    # Three one-second intervals. A constant 0.1 offset is observed prior to issue.
    x = torch.zeros(601, 12)
    x[:, 9:] = 0.1
    x[201:401, 10] += 1
    x[201:401, 1] = torch.arange(1, 201) / 200
    x[401:, 1] = 1
    out = impulse_curve(x)
    assert out.shape == (2, 5, 3)
    torch.testing.assert_close(out[0, :, 1], torch.arange(5) / 4)
    torch.testing.assert_close(out[1, :, 1], torch.ones(5))
    x[301:, 9:] = 10.0
    x[301:, :3] = -5.0
    torch.testing.assert_close(impulse_curve(x)[0, :3], out[0, :3])
    assert not torch.equal(impulse_curve(x)[0, 3:], out[0, 3:])


def test_readout_inputs_stop_at_issue_plus_elapsed_time() -> None:
    x = torch.randn(628, 12)
    for elapsed in (0, 50, 100, 150):
        p = observed(x, elapsed)
        assert p.series.shape == (2, 21, 6)
        assert p.sensor.shape == (2, 20, 12)
        assert p.rpm.numel() == 0
        assert torch.equal(p.series[0, -1], x[200 + elapsed, :6])
        y = x.clone()
        y[201 + elapsed :] = 900
        q = observed(y, elapsed)
        assert torch.equal(p.series[0], q.series[0])
        assert torch.equal(p.sensor[0], q.sensor[0])
    for bad in (-1, 30, 200):
        with pytest.raises(ValueError):
            observed(x, bad)
    with pytest.raises(ValueError):
        impulse_curve(x[:400])
