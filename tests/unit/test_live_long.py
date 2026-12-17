from __future__ import annotations

from scripts.live_long import CHOOSING, CONFIRMING, EPISODES, KEPT, RATES


def test_the_choosing_and_confirming_cities_are_split_by_a_rule_named_before_any_run() -> None:
    assert len(KEPT) == 19 and list(KEPT) == sorted(KEPT)
    assert CHOOSING == KEPT[1::2] and CONFIRMING == KEPT[0::2]
    assert len(CHOOSING) == 9 and len(CONFIRMING) == 10 and not set(CHOOSING) & set(CONFIRMING)


def test_a_life_is_episodes_one_to_thirty_and_each_version_has_one_rate() -> None:
    assert EPISODES == tuple(range(1, 31))
    assert RATES == {"A": 1e-4, "B": 1e-4, "C": 1e-4}
