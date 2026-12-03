"""Settings shared by every test module."""

import functools
import os
from typing import Any

import pytest

# The tests run in parallel, one worker per core. One thread per worker keeps
# the workers' torch and BLAS thread pools from competing for the cores. This
# module loads before numpy or torch is imported, and before the workers
# start, so each worker inherits it.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

# Imported after the thread settings, which numpy reads when it loads.
from prolearn.resources import _git_state as _REAL_GIT_STATE  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add ``--runslow``, which runs the tests marked slow as well."""
    parser.addoption(
        "--runslow",
        action="store_true",
        help="also run the tests marked slow, as CI does",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Leave out the tests marked slow, unless ``--runslow`` is given."""
    if config.getoption("--runslow"):
        return
    slow = [item for item in items if item.get_closest_marker("slow")]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if not item.get_closest_marker("slow")]


@functools.cache
def _git_state_once() -> tuple[tuple[str, Any], ...]:
    return tuple(_REAL_GIT_STATE().items())


@pytest.fixture(autouse=True)
def _read_git_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the checkout's git state once per process, not at every
    ``resources()`` call, which starts three git processes.

    ``tests/test_resources.py`` puts the real reader back to test it.
    """
    from prolearn import resources

    monkeypatch.setattr(resources, "_git_state", lambda: dict(_git_state_once()))
