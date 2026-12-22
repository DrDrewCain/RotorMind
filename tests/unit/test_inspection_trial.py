import torch
import pytest
from scripts import inspection_trial as ins


def test_speaker_overrides_release_folder():
    base = "Mel-spectrogram data/"
    assert ins.metadata(base + "Subject 1-5/test/stop/participant_2_100.jpeg") == (2, "stop")
    assert ins.metadata(base + "Subject 6-8/subject 8/train/continue/9.jpeg") == (8, "continue")
    with pytest.raises(ValueError):
        ins.metadata(base + "Subject 1-5/test/stop/participant_8_100.jpeg")
    with pytest.raises(ValueError):
        ins.metadata(base + "Subject 6-8/subject 7/train/no/1.jpeg")


def test_updates_are_delayed_and_session_local():
    x = torch.nn.functional.normalize(torch.randn(8, 896))
    scores = torch.zeros(8, 11)
    y = torch.arange(8) % 3
    first = ins.adapt(x, scores, y)
    assert torch.equal(first, ins.adapt(x, scores, y))
    assert torch.equal(first[0], scores[0])
    y[4:] = (y[4:] + 1) % 3
    changed = ins.adapt(x, scores, y)
    assert torch.equal(first[:5], changed[:5]) and not torch.equal(first[5:], changed[5:])


def test_safety_gate_includes_rare_keyword_and_false_alarms():
    labels = ["stop"] * 100 + ["hover"] * 10 + ["continue"] * 100 + ["birds"] * 200
    p = [ins.intent(k) for k in labels]
    assert ins.measure(labels, p)["passed"]
    p[-1] = 1
    assert not ins.measure(labels, p)["passed"]
    p[-1] = 0
    p[100:102] = [0, 0]
    assert not ins.measure(labels, p)["passed"]


def test_evaluation_speaker_is_rejected_before_fitting():
    rows = [dict(speaker=i) for i in range(1, 7)]
    with pytest.raises(ValueError, match="development"):
        ins.fit(torch.zeros(6, 128, 64), rows, torch.zeros(11, 896))


def test_band_normalization_cannot_see_other_examples():
    x = torch.rand(4, 128, 64)
    expected = ins.contrast(x)
    assert expected.isfinite().all()
    assert torch.allclose(ins.contrast(x[:1]), expected[:1])
    shifted = x * 0.2
    torch.testing.assert_close(ins.contrast(shifted), expected, atol=0.00001, rtol=0.00001)
    assert not ins.contrast(torch.ones_like(x)).any()


def test_spectral_readout_uses_existing_latent_width():
    net = ins.SpectralInput().eval()
    states, _ = net(torch.rand(3, 128, 64))
    assert states.shape == (3, 896)
    torch.testing.assert_close(states.norm(dim=1), torch.ones(3))
