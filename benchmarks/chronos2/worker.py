"""Chronos-2, a pretrained forecaster with covariates, as a prolearn worker.

Chronos-2 (Ansari et al. 2025, arXiv 2510.15821) reads the label series with
the inputs as past covariates, and the inputs of the steps ahead as known
future covariates. It trains on nothing. Its weights, ``amazon/chronos-2``,
are under the Apache License 2.0. Missing future inputs are NaN, which the
model masks.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from prolearn_worker import claim_stdout, serve

claim_stdout()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from chronos import Chronos2Pipeline  # noqa: E402
from prolearn_worker.forecast import ForecasterModel  # noqa: E402
from prolearn_worker.size import network_size  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402


class Chronos2Model(ForecasterModel):
    """Chronos-2's median forecast, from the whole history as context.

    Parameters
    ----------
    model_id : str, default="amazon/chronos-2"
        The weights on the Hugging Face Hub.
    revision : str
        The weights' commit, so every run reads the same weights.
    device : str, default="cpu"
        Where the model runs.
    batch_size : int, default=256
        The series per forward pass, counting each covariate as a series.
    """

    def __init__(
        self,
        model_id: str = "amazon/chronos-2",
        revision: str = "29ec3766d36d6f73f0696f85560a422f50e8498c",
        device: str = "cpu",
        batch_size: int = 256,
    ) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.batch_size = batch_size
        self.pipeline = Chronos2Pipeline.from_pretrained(
            model_id, revision=revision, device_map=device
        )
        # The weights and buffers, each storage counted once, as a pickle would.
        tensors = [*self.pipeline.model.parameters(), *self.pipeline.model.buffers()]
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage() for t in tensors
        }
        self.weight_bytes = sum(s.nbytes() for s in storages.values())
        self._size = network_size(self.pipeline.model)

    def state_bytes(self) -> int:
        """Return the size of the weights and the history the model holds."""
        return self.weight_bytes + super().state_bytes()

    def model_size(self) -> tuple[int, int]:
        """Return the weights and the bytes of the model's ``state_dict``."""
        return self._size

    def forecast(
        self,
        y: np.ndarray,
        X: np.ndarray,
        futures: list[np.ndarray],
    ) -> tuple[list[np.ndarray], float]:
        """Forecast each future's median, with one call on all of them."""
        horizon = max(len(f) for f in futures)
        names = [f"x{j}" for j in range(X.shape[1])]
        inputs: list[dict[str, Any]] = []
        for future in futures:
            # Every input must cover the same horizon, so short ones pad with NaN.
            padded = np.full((horizon, X.shape[1]), np.nan)
            padded[: len(future)] = future
            inputs.append(
                {
                    "target": y.astype(np.float32),
                    "past_covariates": {
                        n: X[:, j].astype(np.float32) for j, n in enumerate(names)
                    },
                    "future_covariates": {
                        n: padded[:, j].astype(np.float32) for j, n in enumerate(names)
                    },
                }
            )
        counter = FlopCounterMode(display=False)
        with torch.inference_mode(), counter:
            quantiles, _ = self.pipeline.predict_quantiles(
                inputs,
                prediction_length=horizon,
                quantile_levels=[0.5],
                batch_size=self.batch_size,
            )
        medians = [
            q[0, : len(f), 0].float().numpy().astype(np.float64)
            for q, f in zip(quantiles, futures, strict=True)
        ]
        return medians, float(counter.get_total_flops())


if __name__ == "__main__":
    serve(Chronos2Model(**json.loads(sys.argv[1])))
