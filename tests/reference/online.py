"""The online learner and its evaluation, written line by line from the pages.

Plain Python loops over steps, samples, futures and offsets, with no
vectorization, to check :func:`prolearn.model_selection.evaluate_over_time`
on small streams.
"""

from __future__ import annotations

from typing import Any


class ParityMemory:
    """A toy learner: predict the latest label seen at a step of the same parity.

    It predicts 0 before it has seen such a label. Each update counts once
    and keeps the latest label of each parity in the samples it receives.
    """

    def __init__(self) -> None:
        self.memory: dict[int, int] = {}
        self.received: list[list[int]] = []
        self.n_iter_ = 0
        self.n_updates_ = 0
        self.classes_: Any = None

    def partial_fit(self, X: Any, y: Any, *, t: Any, classes: Any) -> ParityMemory:
        """Remember the latest label of each parity among the samples."""
        self.classes_ = classes
        steps = [int(s) for s in t]
        self.received.append(steps)
        for step, label in zip(steps, y, strict=True):
            self.memory[step % 2] = int(label)
        if steps:
            self.n_updates_ += 1
        return self

    def fit(
        self, X: Any, y: Any, *, t: Any, span: Any = None, classes: Any
    ) -> ParityMemory:
        """Forget everything, then learn from the samples as one update."""
        self.memory = {}
        self.n_updates_ = 0
        self.partial_fit(X, y, t=t, classes=classes)
        self.n_iter_ = 1 if len(t) else 0
        return self

    def predict(self, X: Any, *, t: Any) -> Any:
        """Predict the remembered label of each step's parity."""
        import numpy as np

        return np.array([self.memory.get(int(s) % 2, 0) for s in t])


def reference_evaluate(
    learner: ParityMemory,
    stream: list[tuple[int, int]],
    futures: list[tuple[int, int, int, int]],
    weights: list[float],
    buffer_size: int,
    mode: str = "online",
    buffer_unit: str = "steps",
) -> list[dict[str, Any]]:
    """Run the online or batch learner and evaluate it, as the pages state.

    Parameters
    ----------
    learner : ParityMemory
        The learner, trained in place.
    stream : list of (step, label)
        The stream, ordered by step. Its input is ignored.
    futures : list of (checkpoint, future, step, label)
        The futures.
    weights : list of float
        :math:`w_1, \\ldots, w_H`.
    buffer_size : int
        :math:`m`, for the online learner.
    mode : {"online", "batch"}
        Which learner.
    buffer_unit : {"steps", "samples"}
        What ``buffer_size`` counts.

    Returns
    -------
    list of dict
        ``t``, ``prospective_risk`` and ``instantaneous_risk`` per checkpoint.
    """
    checkpoints = sorted({c for c, _, _, _ in futures})
    last = max([s for s, _ in stream] + checkpoints)
    # initialize theta_0
    if mode == "batch":
        learner.fit([], [], t=[], classes=[0, 1])
    else:
        learner.partial_fit([], [], t=[], classes=[0, 1])
    buffer: list[tuple[int, int]] = []
    records = []
    # A batch learner has no instantaneous risk until it fits on a sample.
    fitted = False
    for t in range(last + 1):
        new = [(s, label) for s, label in stream if s == t]
        instantaneous = None
        if t in checkpoints and new and (fitted or mode != "batch"):
            # c_t from theta_{t-1}, before learning on step t
            guesses = learner.predict(None, t=[s for s, _ in new])
            instantaneous = sum(
                int(g != label) for g, (_, label) in zip(guesses, new, strict=True)
            ) / len(new)
        if mode == "batch":
            # perceive (h): keep every sample
            buffer = buffer + new
            # learn (u): fit from scratch at a checkpoint, else keep theta
            if t >= 1 and t in checkpoints and buffer:
                learner.fit(
                    None,
                    [label for _, label in buffer],
                    t=[s for s, _ in buffer],
                    span=(1, t),
                    classes=[0, 1],
                )
                fitted = True
        else:
            if buffer_unit == "steps":
                # perceive (h): keep the samples of steps t - m + 1 to t
                buffer = [(s, y) for s, y in buffer + new if s > t - buffer_size]
            else:
                # perceive (h): keep the latest max(m, N_t) samples
                buffer = (buffer + new)[-max(buffer_size, len(new)) :]
            # learn (u): one partial_fit on the buffer, none at a step with no
            # samples
            if new:
                learner.partial_fit(
                    None,
                    [label for _, label in buffer],
                    t=[s for s, _ in buffer],
                    classes=[0, 1],
                )
        if t not in checkpoints:
            continue
        # prospective risk: the mean over futures of the weighted step errors,
        # renormalized over steps that have samples
        totals = []
        for k in sorted({f for c, f, _, _ in futures if c == t}):
            weighted, mass = 0.0, 0.0
            for delta in range(1, len(weights) + 1):
                cell = [
                    label
                    for c, f, s, label in futures
                    if c == t and f == k and s == t + delta
                ]
                if not cell:
                    continue
                guesses = learner.predict(None, t=[t + delta] * len(cell))
                error = sum(int(g != y) for g, y in zip(guesses, cell, strict=True))
                weighted += weights[delta - 1] * error / len(cell)
                mass += weights[delta - 1]
            totals.append(weighted / mass)
        records.append(
            {
                "t": t,
                "prospective_risk": sum(totals) / len(totals),
                "instantaneous_risk": instantaneous,
            }
        )
    return records
