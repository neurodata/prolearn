"""DeepAR, an autoregressive recurrent forecaster, as a prolearn worker.

DeepAR (Salinas et al. 2020, International Journal of Forecasting 36(3),
arXiv 1704.04110) is a recurrent network that reads the previous label and
the covariates and outputs the next label's distribution. It runs here
through ``neuralforecast`` (Apache License 2.0), with its default sizes: two
LSTM layers of 128 units and a Student-t likelihood. At each change of the
history it trains from new initial weights, seeded the same each time. The
inputs enter as future exogenous columns, known at every step of the
history and of each continuation. A missing future input reads as 0.

``neuralforecast`` forecasts by feeding back the mean of each step's
distribution. The forecast median is that step's Student-t median, which
equals its mean, since ``neuralforecast`` keeps the degrees of freedom above
3. So the worker reads the exact mean, the output column named for the
model, and not the ``-median`` column, which is a quantile of 100 sampled
draws. The forecast is then deterministic given the weights.
"""

from __future__ import annotations

import json
import logging
import sys
import warnings

from prolearn_worker import claim_stdout, serve

claim_stdout()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.models import DeepAR  # noqa: E402
from prolearn_worker.forecast import ForecasterModel  # noqa: E402
from prolearn_worker.size import network_size  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

# Lightning reports each fit on the log, which would flood the worker's.
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="lightning")
warnings.filterwarnings("ignore", module="pytorch_lightning")
warnings.filterwarnings("ignore", module="neuralforecast")
# Under the FLOP counter, torch splits the LSTM into oneDNN's kernel, which
# torch for Apple's CPU lacks. Without oneDNN, it splits into matrix products.
torch.backends.mkldnn.enabled = False


class DeepARModel(ForecasterModel):
    """DeepAR's median forecast, trained on the history at each change.

    Parameters
    ----------
    horizon : int, default=200
        The steps ahead each forecast covers. A continuation may be shorter,
        but not longer.
    input_size : int, default=100
        The steps the network reads before each label it trains on, and
        before the first step it forecasts.
    max_steps : int, default=1000
        The training steps of each fit.
    lstm_n_layers : int, default=2
        The LSTM layers.
    lstm_hidden_size : int, default=128
        The units in each LSTM layer.
    random_state : int, default=0
        The seed of each fit's initial weights and windows.
    device : str, default="cpu"
        Where the model trains and runs: Lightning's ``accelerator``.
    n_threads : int or None, default=None
        Torch's CPU threads. By default, torch's own choice.
    """

    def __init__(
        self,
        horizon: int = 200,
        input_size: int = 100,
        max_steps: int = 1000,
        lstm_n_layers: int = 2,
        lstm_hidden_size: int = 128,
        random_state: int = 0,
        device: str = "cpu",
        n_threads: int | None = None,
    ) -> None:
        super().__init__()
        if n_threads is not None:
            torch.set_num_threads(n_threads)
        self.horizon = horizon
        self.input_size = input_size
        self.max_steps = max_steps
        self.lstm_n_layers = lstm_n_layers
        self.lstm_hidden_size = lstm_hidden_size
        self.random_state = random_state
        self.device = device
        self.forecaster: NeuralForecast | None = None
        self.weight_bytes = 0
        self._size: tuple[int, int] | None = None
        self.n_updates = 0

    def _frame(self, y: np.ndarray, X: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame({"unique_id": "u", "ds": np.arange(1, y.size + 1)})
        frame["y"] = y.astype(np.float64)
        for j in range(X.shape[1]):
            frame[f"x{j}"] = X[:, j]
        return frame

    def train(self, y: np.ndarray, X: np.ndarray) -> float:
        """Fit DeepAR to the history, from new initial weights."""
        model = DeepAR(
            h=self.horizon,
            input_size=self.input_size,
            futr_exog_list=[f"x{j}" for j in range(X.shape[1])],
            max_steps=self.max_steps,
            lstm_n_layers=self.lstm_n_layers,
            lstm_hidden_size=self.lstm_hidden_size,
            start_padding_enabled=True,
            random_seed=self.random_state,
            accelerator=self.device,
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
        )
        self.forecaster = NeuralForecast(models=[model], freq=1)
        counter = FlopCounterMode(display=False)
        with counter:
            self.forecaster.fit(self._frame(y, X))
        trained = self.forecaster.models[0]
        self.weight_bytes = sum(
            p.numel() * p.element_size() for p in trained.parameters()
        )
        self._size = network_size(trained)
        self.n_updates = self.max_steps
        return float(counter.get_total_flops())

    def forecast(
        self,
        y: np.ndarray,
        X: np.ndarray,
        futures: list[np.ndarray],
    ) -> tuple[list[np.ndarray], float]:
        """Forecast each future's median, with one call on all of them."""
        if self.forecaster is None:
            raise RuntimeError("the model has not trained")
        if max(len(f) for f in futures) > self.horizon:
            raise ValueError(f"a continuation runs past the horizon {self.horizon}")
        names = [f"x{j}" for j in range(X.shape[1])]
        past, ahead = [], []
        steps = np.arange(y.size + 1, y.size + self.horizon + 1)
        for k, future in enumerate(futures):
            # Each continuation is a series of its own with the same history.
            # Its inputs ahead fill the horizon, and a missing one reads as 0.
            padded = np.zeros((self.horizon, X.shape[1]))
            padded[: len(future)] = np.nan_to_num(future, nan=0.0)
            past.append(self._frame(y, X).assign(unique_id=k))
            ahead.append(
                pd.DataFrame({"unique_id": k, "ds": steps}).join(
                    pd.DataFrame(padded, columns=names)
                )
            )
        counter = FlopCounterMode(display=False)
        with torch.inference_mode(), counter:
            out = self.forecaster.predict(
                df=pd.concat(past, ignore_index=True),
                futr_df=pd.concat(ahead, ignore_index=True),
            )
        out = out.sort_values(["unique_id", "ds"])
        medians = [
            out.loc[out["unique_id"] == k, "DeepAR"].to_numpy(np.float64)[: len(f)]
            for k, f in enumerate(futures)
        ]
        return medians, float(counter.get_total_flops())

    def state_bytes(self) -> int:
        """Return the size of the weights and the history the model holds."""
        return self.weight_bytes + super().state_bytes()

    def model_size(self) -> tuple[int, int] | None:
        """Return the weights and the bytes of the trained network's
        ``state_dict``, or None before training."""
        return self._size


if __name__ == "__main__":
    serve(DeepARModel(**json.loads(sys.argv[1])))
