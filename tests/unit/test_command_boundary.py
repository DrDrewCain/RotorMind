import pytest

from scripts.command_boundary import check, terminal
from src.speech.command_encoder import THRESHOLD


def test_a_complete_word_is_required() -> None:
    assert terminal(" Stop.", True) == 1
    assert terminal("  PAUSE!", True) == 1
    assert terminal("Resume", True) == 2
    assert terminal(" Survey?", True) == 4
    for other in (
        "do not stop",
        "stop the music",
        "stop. resume",
        "stopit",
        "",
        "re-sume",
        "Stop2",
    ):
        assert terminal(other, True) == 0
    assert not terminal("stop", False)


def test_veto_and_secondary_agreement_are_distinct() -> None:
    assert check(2, 2, 1, 0.99) == (0, 0)
    assert check(2, 2, 0, 1) == (0, 0)
    assert check(1, 1, 1, 0.4) == (1, 1)
    assert check(0, 2, 2, THRESHOLD - 0.001) == (0, 0)
    assert check(0, 2, 2, THRESHOLD) == (0, 2)
    with pytest.raises(ValueError):
        check(1, 2, 2, 0.99)
    with pytest.raises(ValueError):
        check(0, 3, 3, 0.99)
    with pytest.raises(ValueError):
        check(0, 4, 4, float("nan"))


def test_acoustic_route_guards_only_its_own_single_words() -> None:
    import torch
    from scripts.utterance_context import route

    current = torch.tensor([0, 1, 2, 3, 4, 5, 0, 0, 2, 0])
    specialist = torch.tensor([2, 2, 4, 1, 1, 1, 4, 3, 2, 1])
    probability = torch.tensor([0.9, 0.8, 0.1, 0.2, 0.4, 0.99, 0.99, 1.0, 0.9, 0.3])
    windows = torch.tensor([1, 1, 1, 2, 1, 1, 2, 1, 2, 1])
    veto, combined = route(current, specialist, probability, windows)
    assert veto.tolist() == [0, 1, 0, 3, 0, 5, 0, 0, 0, 0]
    assert combined.tolist() == [2, 1, 0, 3, 0, 5, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        route(current, specialist, probability, windows[:5])
    probability[0] = float("nan")
    with pytest.raises(ValueError):
        route(current, specialist, probability, windows)


def test_full_phrases_cannot_create_substitute_or_expand_an_order() -> None:
    from scripts.command_audio import phrases
    from scripts.command_boundary import confirm, phrase

    for label, text in phrases():
        assert phrase(" " + text.upper() + "!", True) == label
        assert confirm(label, label, THRESHOLD) == label
        assert not phrase(text, False)
        assert not confirm(label, label, THRESHOLD - 0.001)
    for text in (
        "go home?",
        "I have a red car.",
        "go home. stop!",
        "Do not go home",
        "Don't stop",
        "Don't go home.",
        "find the purple parcel later",
    ):
        assert not phrase(text, True)
    assert confirm(0, 2, 1.0) == confirm(2, 3, 1.0) == 0
    with pytest.raises(ValueError):
        confirm(4, 4, float("nan"))
