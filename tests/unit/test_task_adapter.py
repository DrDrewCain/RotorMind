import json
from pathlib import Path

import pytest
import torch

from scripts.task_adapter import SPLITS, WIDTH, fit, records


def test_duplicate_across_splits_and_bad_input(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    row = {"input": "D1 charge", "target": "charge", "split": "train"}
    path.write_text(
        json.dumps(row) + "\n" + json.dumps(dict(row, input=" d1  CHARGE ", split="test"))
    )
    with pytest.raises(ValueError, match="Duplicate"):
        records(path, True)
    for value in [[], " ", [0] * WIDTH, [float("nan")] * WIDTH, [True] * WIDTH]:
        path.write_text(json.dumps({"input": value}))
        with pytest.raises(ValueError):
            records(path, False)


def test_fit_touches_only_adapter_and_keeps_test_out_of_selection() -> None:
    labels = ["inspect", "return"]
    rows = [{"target": label, "split": split} for split in SPLITS for label in labels]
    x = torch.eye(WIDTH)[: len(rows) + len(labels)]
    original = x.clone()
    torch.manual_seed(200)
    model, score = fit(rows, x, labels, 2, 2)
    assert torch.equal(x, original)
    assert sum(p.numel() for p in model.parameters()) == 4 * WIDTH
    assert score["n"] == 2
    assert sum(map(sum, score["confusion"])) == 2
    other = x.clone()
    other[4:6] = -other[4:6]
    torch.manual_seed(200)
    second, result = fit(rows, other, labels, 2, 2)
    assert score["selected"] == result["selected"]
    for k, v in model.state_dict().items():
        assert torch.equal(v, second.state_dict()[k])
    with pytest.raises(ValueError, match="Duplicate"):
        x[4] = x[0]
        fit(rows, x, labels, 2, 2)
    with pytest.raises(ValueError, match="validation"):
        fit(rows[:3] + rows[4:], original[[0, 1, 2, 4, 5, 6, 7]], labels, 2, 2)
