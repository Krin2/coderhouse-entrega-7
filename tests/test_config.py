import pytest

from app.config import load_settings


def test_defaults():
    settings = load_settings({})
    assert (settings.max_steps, settings.max_revisions, settings.recursion_limit) == (8, 2, 25)


def test_recursion_limit_must_cover_max_steps():
    with pytest.raises(ValueError, match="RECURSION_LIMIT"):
        load_settings({"MAX_STEPS": "20"})
