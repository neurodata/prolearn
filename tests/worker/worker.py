"""A minimal worker, used only in tests of the subprocess protocol.

Its model predicts the most frequent label seen so far, weighted by the
label counts. Its hyperparameters make it misbehave on purpose: print to
standard output, raise, exit, or sleep.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

from prolearn_worker import claim_stdout, serve

claim_stdout()
# Printed after the claim, so it goes to standard error.
print("the test worker is starting")

import numpy as np  # noqa: E402


class MajorityModel:
    """Predict the label counts seen so far.

    Parameters
    ----------
    smoothing : float, default=1.0
        Added to each count.
    noise : bool, default=False
        Print to standard output in every call.
    fail_on : str or None, default=None
        Raise ``ValueError`` in this call. ``"reply"`` makes ``predict``
        return an object array, which cannot be sent.
    exit_on : str or None, default=None
        Exit with code 3 in this call.
    sleep : float, default=0.0
        Seconds to sleep in every call.
    """

    def __init__(
        self,
        smoothing: float = 1.0,
        noise: bool = False,
        fail_on: str | None = None,
        exit_on: str | None = None,
        sleep: float = 0.0,
    ) -> None:
        self.smoothing = smoothing
        self.noise = noise
        self.fail_on = fail_on
        self.exit_on = exit_on
        self.sleep = sleep
        self.n_updates = 0
        self.n_iter: int | None = None

    def _misbehave(self, call: str) -> None:
        if self.noise:
            print(f"noise from {call}")
            os.write(1, b"raw noise\n")
        if self.sleep:
            time.sleep(self.sleep)
        if call == self.fail_on:
            raise ValueError(f"failed in {call} on purpose")
        if call == self.exit_on:
            os._exit(3)
        print(f"{call} on pid {os.getpid()}", file=sys.stderr)

    def fit(self, X: Any, y: Any, t: Any, classes: Any = None) -> None:
        """Count the labels from scratch."""
        self._misbehave("fit")
        self.classes = np.unique(classes)
        self.counts = np.zeros(self.classes.size)
        self.n_updates = 0
        self._learn(y)
        self.n_iter = 1

    def partial_fit(self, X: Any, y: Any, t: Any, classes: Any = None) -> None:
        """Add the labels to the counts."""
        self._misbehave("partial_fit")
        if not hasattr(self, "counts"):
            self.classes = np.unique(classes)
            self.counts = np.zeros(self.classes.size)
        self._learn(y)

    def _learn(self, y: Any) -> None:
        np.add.at(self.counts, np.searchsorted(self.classes, y), 1)
        self.n_updates += np.size(y)

    def predict_proba(self, X: Any, t: Any) -> np.ndarray:
        """Return the smoothed label frequencies for every row."""
        self._misbehave("predict_proba")
        p = self.counts + self.smoothing
        return np.tile(p / p.sum(), (len(X), 1))

    def predict(self, X: Any, t: Any) -> np.ndarray:
        """Return the most frequent label for every row."""
        self._misbehave("predict")
        if self.fail_on == "reply":
            return np.array([object()] * len(X))
        p = self.counts + self.smoothing
        return np.full(len(X), self.classes[int(np.argmax(p))])

    def count_flops(self, call: str, **arrays: Any) -> float:
        """Count one FLOP per input value, as a stand-in for a profile."""
        return float(arrays["X"].size)

    def state_bytes(self) -> int:
        """Return the size of the counts and labels."""
        return self.counts.nbytes + self.classes.nbytes

    def model_size(self) -> tuple[int, int]:
        """Return the counts, which prediction reads, and their bytes."""
        return self.counts.size, self.counts.nbytes


if __name__ == "__main__":
    serve(MajorityModel(**json.loads(sys.argv[1])))
