import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.replay_status import publish


def test_concurrent_reports_retain_each_final_result(tmp_path):
    path = tmp_path / "studies.json"
    path.write_text('{"prior":true}')

    def writer(key):
        for step in range(12):
            publish(path, key, {"step": step})
            assert json.loads(path.read_bytes())[key] == {"step": step}

    keys = ["flight", "audio", "camera", "panorama"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(writer, keys))
    assert json.loads(path.read_bytes()) == {
        "prior": True, **{key: {"step": 11} for key in keys}
    }


def test_invalid_report_preserves_prior_status(tmp_path):
    path = tmp_path / "studies.json"
    publish(path, "flight", {"step": 4})
    with pytest.raises(ValueError):
        publish(path, "flight", {"step": float("nan")})
    assert json.loads(path.read_bytes()) == {"flight": {"step": 4}}
