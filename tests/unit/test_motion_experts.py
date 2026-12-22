import torch
from scripts.motion_experts import Experts, features, route


def test_inference_has_only_the_observed_prefix_and_control_blinds_latent():
    x = torch.randn(8, 41, 6)
    x[0, :, 0:3] = 0
    x[1, :, 0:3] = 5
    a = features(x[:, :21])
    idx = route(x[:, :21])
    assert idx[0] == 0 and idx[1] == 1
    model = Experts(False).eval()
    z = torch.randn(8, 64)
    out = model(a, z, idx)
    x[:, 21:] *= -100
    other = model(features(x[:, :21]), z + 1, route(x[:, :21]))
    for left, right in zip(out, other, strict=True):
        assert torch.equal(left, right)
    assert out[0].shape == (8, 4, 7)
    assert out[1].shape == (8, 4, 3)
    assert out[2].shape == (8, 3)
