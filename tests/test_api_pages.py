"""Each API page lists exactly its module's public names."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

API = Path(__file__).resolve().parents[1] / "docs" / "api"
PAGES = sorted(API.glob("*.rst"))


def listed(page: Path) -> set[str]:
    """The names in a page's autosummary table."""
    text = page.read_text()
    table = text.split(".. autosummary::", 1)[1]
    return set(re.findall(r"^   (\w+)$", table, flags=re.MULTILINE))


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_lists_the_modules_public_names(page: Path) -> None:
    """A module page's table holds every name in ``__all__`` and nothing else."""
    module = importlib.import_module(f"prolearn.{page.stem}")
    assert listed(page) == set(module.__all__)


def test_every_public_module_has_a_page() -> None:
    """Each public submodule of prolearn has its own API page."""
    init = importlib.import_module("prolearn").__file__
    assert init is not None
    package = Path(init).parent
    modules = {
        p.stem if p.is_file() else p.name
        for p in package.iterdir()
        if not p.name.startswith("_")
        and (p.suffix == ".py" or (p / "__init__.py").exists())
    }
    assert modules == {p.stem for p in PAGES}
