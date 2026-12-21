"""Shared test configuration for the RotorMind source checkout."""

from hashlib import sha256

import pytest


@pytest.fixture
def three_module(monkeypatch: pytest.MonkeyPatch) -> bytes:
    """Exercise HTTP guards without requiring a downloaded renderer on CI."""
    from scripts import world_lab

    module = b"export const REVISION = 'test';"
    monkeypatch.setattr(world_lab, "THREE_HASH", sha256(module).hexdigest())
    return module
