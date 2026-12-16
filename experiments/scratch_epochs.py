"""Score one arm's fits after each of several epoch counts, in one run.

    python experiments/scratch_epochs.py SETTING ARM SEED OUT.json --epochs 5 10 100

Exploratory. For a batch GRU that trains a fixed number of epochs, the first K
epochs of a long fit are the fit of K epochs, since the arm takes a constant
rate and stops nowhere early. So at each checkpoint it trains once, keeps the
parameters after each K, and scores each on that checkpoint's futures.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from run_settings import ARM_OPTIONS, SETTINGS, checkpoints, split_stream
from torch.utils.flop_counter import FlopCounterMode

from prolearn.nn import TorchGRUClassifier
from prolearn.weights import UniformWeights


class _KeepEpochs(TorchGRUClassifier):
    """A GRU that keeps its parameters and FLOPs after each epoch in ``keep``.

    torch's counter misses the GRU's own operations on MPS. So each gradient
    step's FLOPs are counted on a CPU copy of the network, once per shape of
    its inputs, which fixes them.
    """

    def watch(self, keep: list[int], counts: dict[Any, int]) -> None:
        self._keep, self._counts, self._done, self._flops = keep, counts, 0, 0
        self.kept: dict[int, tuple[dict[str, Any], int, int]] = {}

    def _step(self, sequences: Any, targets: Any, shares: Any = None) -> float:
        context, queries, offsets = sequences
        key = (*context.shape, *queries.shape, int(offsets.max()), shares is None)
        if key not in self._counts:
            network = self._network
            self._network = copy.deepcopy(network).to("cpu")
            with FlopCounterMode(display=False) as counter:
                logits = self._query_logits(tuple(x.to("cpu") for x in sequences))
                logits.sum().backward()
            self._network = network
            self._counts[key] = counter.get_total_flops()
        self._flops += self._counts[key]
        return super()._step(sequences, targets, shares)

    def _epoch(self, X: Any, labels: Any, steps: Any, last_step: int) -> float | None:
        loss = super()._epoch(X, labels, steps, last_step)
        self._done += 1
        if self._done in self._keep:
            self.kept[self._done] = (
                copy.deepcopy(self._network.state_dict()),
                self._flops,
                self.n_updates_,
            )
        return loss


def main() -> None:
    """Train at each checkpoint, and score every kept epoch count."""
    parser = argparse.ArgumentParser()
    parser.add_argument("setting")
    parser.add_argument("arm")
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stop", type=int, help="the last checkpoint to score")
    parser.add_argument("--epochs", type=int, nargs="+", required=True)
    args = parser.parse_args()
    setting, options = SETTINGS[args.setting], ARM_OPTIONS[args.arm]
    if options["early_stopping"] or max(args.epochs) > options["max_iter"]:
        raise SystemExit("the arm must train a fixed number of epochs, at least K")
    if setting["samples_per_step"] != 1:
        raise SystemExit("the risk here is a plain mean, for one sample per step")
    X, y, t, futures = split_stream(setting, args.seed)
    arguments: dict[str, Any] = {
        "n_queries": 8,
        **options,
        "weights": UniformWeights(setting["horizon"]),
        "random_state": args.seed,
        "device": args.device,
    }
    counts: dict[Any, int] = {}
    records = []
    for now in checkpoints(setting):
        if args.stop is not None and now > args.stop:
            break
        start = time.perf_counter()
        seen = t <= now
        model = _KeepEpochs(**arguments)
        model.watch(args.epochs, counts)
        model.fit(X[seen], y[seen], t=t[seen], classes=[0, 1])
        rows = futures["checkpoint"] == now
        for epochs in args.epochs:
            # A stream no longer than the context takes no step.
            state, flops, updates = model.kept.get(
                epochs, (model._network.state_dict(), 0, 0)
            )
            model._network.load_state_dict(state)
            guess = model.predict(futures["X"][rows], t=futures["t"][rows])
            records.append(
                {
                    "t": now,
                    "epochs": epochs,
                    "risk": float(np.mean(guess != futures["y"][rows])),
                    "fit_flops": flops,
                    "fit_updates": updates,
                }
            )
        seconds = round(time.perf_counter() - start, 1)
        print(now, seconds, [r["risk"] for r in records if r["t"] == now], flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run: dict[str, Any] = {
            "setting": args.setting,
            "arm": args.arm,
            "seed": args.seed,
        }
        run["device"] = model.device_
        args.out.write_text(json.dumps({**run, "records": records}, indent=1))


if __name__ == "__main__":
    main()
