import torch
from scripts.tii_dynamics import force_features


def test_force_features_do_not_use_the_outcome():
    data = torch.randn(9, 41, 12)
    latent = torch.randn(9, 64)
    before = force_features(data, latent)
    data[:, 21:] += 100
    for a, b in zip(before, force_features(data, latent), strict=True):
        torch.testing.assert_close(a, b)
