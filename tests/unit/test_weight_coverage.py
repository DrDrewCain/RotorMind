"""Distinguish a routed parameter from one actually updated by SGD."""

import torch
from torch import nn


def test_coverage_counts_once_even_after_reversal_and_excludes_absent_experts():
    from scripts.world_core import apply_step, WeightCoverage

    net = nn.Module()
    net.block = nn.Module()
    net.block.experts = nn.ModuleList([nn.Linear(3, 1, bias=False) for _ in range(2)])
    net.tied = net.block.experts[0]
    p = net.tied.weight
    with torch.no_grad():
        p.fill_(1.0)
    coverage = WeightCoverage()
    for grad in ([0.5, 1e-15, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.0, 0.1]):
        p.grad = torch.tensor([grad])
        assert apply_step(net, coverage)["changed"] == 1
    row = coverage.summary(net)
    assert row["total"] == 6 and row["everChanged"] == 2 and row["neverChanged"] == 4
    assert row["expertsChanged"] == 1 and row["expertsTotal"] == 2
    assert row["groups"]["block.experts.0"] == {"total": 3, "everChanged": 2}
    assert row["groups"]["block.experts.1"]["everChanged"] == 0


def test_routed_coverage_bounds_add_shared_once_and_one_expert_per_layer():
    from scripts.world_core import routed_bounds

    groups = {
        "shared": {"total": 8, "everChanged": 3},
        "a.experts.0": {"total": 10, "everChanged": 2},
        "a.experts.1": {"total": 10, "everChanged": 9},
        "b.experts.0": {"total": 7, "everChanged": 4},
        "b.experts.1": {"total": 7, "everChanged": 1},
    }
    assert routed_bounds(groups) == {"minChanged": 6, "maxChanged": 16}
