"""Fixtures that several test modules share, as plain functions and values."""

from __future__ import annotations

import contextlib
import http.server
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
"""The checkout's root folder."""


def sign_stream(
    n: int, d: int = 1, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sample per step, labelled by the sign of its first input.

    ``X`` holds ``n`` rows of ``d`` standard normal inputs, ``y`` is 1 where
    the first input is positive, and ``t`` runs from 1 to ``n``.
    """
    X = np.random.default_rng(seed).normal(size=(n, d))
    return X, (X[:, 0] > 0).astype(int), np.arange(1, n + 1)


NOT_FINITE = [np.nan, np.inf, -np.inf]
"""The values a torch learner refuses in its inputs."""


def spoiled(array: np.ndarray, value: float) -> np.ndarray:
    """A copy of ``array`` with ``value`` in the last column of its second row."""
    copied = array.copy()
    copied[1, -1] = value
    return copied


@contextlib.contextmanager
def serve_locally(handler: type[http.server.BaseHTTPRequestHandler]) -> Generator[Any]:
    """Serve ``handler`` on a free local port, for as long as the block runs.

    The server keeps each request in ``requests``, answers with the modes in
    ``modes``, which start as ``["good"]``, and gives its API root as
    ``base``.
    """
    server: Any = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    requests: list[Any] = []
    server.requests = requests
    server.modes = ["good"]
    server.base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    # A short poll lets shutdown return at once, not after the default 0.5 s.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
