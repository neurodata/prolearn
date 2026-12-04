"""The Algorithms pages and the code name the same steps.

Each page marks its steps with ``<!-- step: id -->`` comments. The code, in
the package, the shared worker under ``benchmarks/worker/`` or a worker
that runs a page's algorithm, such as ``benchmarks/astra/`` or
``benchmarks/qwen/``, marks where
each runs with ``# step: id``. A step on one side only fails.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE_TAG = re.compile(r"<!-- step: ([a-z][a-z_]*\.[a-z][a-z_]*) -->")
CODE_TAG = re.compile(r"# step: ([a-z][a-z_]*\.[a-z][a-z_]*)")


def page_steps() -> set[str]:
    """Step ids on the Algorithms pages."""
    pages = (ROOT / "docs" / "algorithms").glob("*.md")
    return {tag for page in pages for tag in PAGE_TAG.findall(page.read_text())}


def code_steps() -> set[str]:
    """Step ids in the package's code and the workers'."""
    roots = (
        ROOT / "src" / "prolearn",
        ROOT / "benchmarks" / "worker",
        ROOT / "benchmarks" / "astra",
        ROOT / "benchmarks" / "qwen",
        ROOT / "benchmarks" / "gemma",
    )
    files = [path for root in roots for path in root.rglob("*.py")]
    return {tag for path in files for tag in CODE_TAG.findall(path.read_text())}


def test_pages_have_steps() -> None:
    """The pages mark at least the online learner's and evaluation's steps."""
    assert {"online.learn", "evaluate.prospective"} <= page_steps()


def test_every_step_is_tagged_on_both_sides() -> None:
    """Every page step appears in the code, and every code step on a page."""
    assert page_steps() == code_steps()
