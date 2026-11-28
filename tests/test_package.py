"""Smoke tests for the installed package."""

from importlib.metadata import version

import prolearn


def test_version_matches_metadata() -> None:
    """The module version equals the installed distribution's version."""
    assert prolearn.__version__ == version("prolearn")
