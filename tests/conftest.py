"""Settings shared by every test module."""

import functools
import inspect
import os
import sys
from typing import Any

import pytest

# The tests run in parallel, one worker per core. One thread per worker keeps
# the workers' torch and BLAS thread pools from competing for the cores. This
# module loads before numpy or torch is imported, and before the workers
# start, so each worker inherits it.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
# Draw without a window, even when the shell names another backend. The
# macOS backend opens one for each figure.
os.environ["MPLBACKEND"] = "Agg"
# Cache bytecode, and pytest's rewrite of each test module, in __pycache__.
# Agents run Python with PYTHONDONTWRITEBYTECODE=1, which otherwise makes
# each worker rewrite and compile every test module at every run.
sys.dont_write_bytecode = False
# The same for the subprocesses the tests start, such as baseline workers,
# which would otherwise compile numpy at each start.
os.environ.pop("PYTHONDONTWRITEBYTECODE", None)

# Imported after the thread settings, which numpy reads when it loads.
from prolearn.resources import _git_state as _REAL_GIT_STATE  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``mps`` marker, which :func:`pytest_runtest_setup` reads."""
    config.addinivalue_line("markers", "mps: needs an MPS device; skipped without")


@functools.cache
def _mps_available() -> bool:
    """Whether torch sees an MPS device. Read once, and only when a test
    marked ``mps`` runs, so modules without torch never import it."""
    import torch

    return bool(torch.backends.mps.is_available())


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a test marked ``mps`` where torch sees no MPS device."""
    if item.get_closest_marker("mps") and not _mps_available():
        pytest.skip("needs MPS")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add ``--runslow``, which runs the tests marked slow as well."""
    parser.addoption(
        "--runslow",
        action="store_true",
        help="also run the tests marked slow, as CI does",
    )


PLOTTING_MODULES = ("test_plotting.py",)
"""Test modules that check only figures."""

PLOTTING_NAMES = (
    "matplotlib",
    "import draw_pages",
    "prolearn.plotting",
    "import _draw",
)
"""Names whose use in a test's own body marks it a figure test."""


COMMITTED_NAMES = ("committed(", "shown_runs(ROOT", "read_runs(ROOT")
"""Calls whose use in a test's own body marks it as reading the committed
runs, which the pushers change on ``main`` with no pull request."""


def _source(item: pytest.Item) -> str:
    """The source of a test's own function, or nothing when it has none."""
    function = getattr(item, "function", None)
    if function is None:
        return ""
    try:
        return inspect.getsource(function)
    except (OSError, TypeError):
        return ""


def _draws(item: pytest.Item) -> bool:
    """Whether a test checks figures: it sits in a figure module, or its body
    imports the plotting code."""
    if item.path.name in PLOTTING_MODULES:
        return True
    return any(name in _source(item) for name in PLOTTING_NAMES)


def _reads_runs(item: pytest.Item) -> bool:
    """Whether a test's body reads the committed runs."""
    return any(name in _source(item) for name in COMMITTED_NAMES)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Mark the figure tests ``plotting``, and the tests that read the
    committed runs ``runs_data``, so CI runs them apart from the required
    check, and a pull request's own checks never read the runs. Leave out the
    tests marked slow, unless ``--runslow`` is given."""
    for item in items:
        if _draws(item):
            item.add_marker(pytest.mark.plotting)
        if _reads_runs(item):
            item.add_marker(pytest.mark.runs_data)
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


@pytest.fixture(autouse=True)
def _cpu_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the GPUs, so a network's ``device="auto"`` takes the CPU and a
    test's numbers are exact on any machine.

    A test that names a device, such as ``device="mps"``, still runs on it.
    A test of ``"auto"`` replaces the same two checks itself.
    """
    from prolearn.nn import _device

    def hidden(torch: Any) -> bool:
        return False

    monkeypatch.setattr(_device, "cuda_available", hidden)
    monkeypatch.setattr(_device, "mps_available", hidden)


SLOW_CALL = 1.0
"""Seconds a fast test may take before the summary names it. A worker's
first torch call takes about 0.5 s, so a lower bar would name whichever
test makes it."""

_slow_calls: list[tuple[str, float]] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Note each test not marked slow whose call took :data:`SLOW_CALL` s."""
    if (
        report.when == "call"
        and report.duration >= SLOW_CALL
        and "slow" not in report.keywords
    ):
        _slow_calls.append((report.nodeid, report.duration))


def pytest_terminal_summary(
    terminalreporter: Any, exitstatus: int, config: pytest.Config
) -> None:
    """Name the fast tests that ran slow, so they get the slow marker."""
    if config.getoption("--runslow") or not _slow_calls:
        return
    terminalreporter.section(f"tests not marked slow that took {SLOW_CALL} s or more")
    for nodeid, seconds in sorted(_slow_calls, key=lambda c: -c[1]):
        terminalreporter.write_line(f"{seconds:5.2f}s {nodeid}")
    terminalreporter.write_line(
        "Shrink each one, or mark it @pytest.mark.slow if it cannot shrink."
    )
