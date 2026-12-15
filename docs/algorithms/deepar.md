# DeepAR

DeepAR is an autoregressive recurrent forecaster (Salinas et al. 2020), from `neuralforecast`. It reads the labels $y_{r} \in \lbrace 0, 1\rbrace$ as a series over steps $r$, with $x_{r} \in \mathbb R$ as a known input, one value per step. At each checkpoint it trains from new parameters on the whole history, and forecasts each step's median.

(arch-deepar)=
## Architecture: DeepAR

```{image} architectures/deepar.svg
:alt: DeepAR, an LSTM that reads the last label and the current x and outputs a Student-t
:class: schematic
```

*__Figure 1.__ DeepAR is an LSTM that reads the last label and the current $x$, and outputs a Student-t over the current label. In the future it feeds back its own mean. prolearn clips the median, which equals the mean, to the interval from 0 to 1 and thresholds it at one half. Two sizes run: the `neuralforecast` default, with 200,072 weights, and a small one of 2,768, near Pro-MLP's size. The figure feeds $y_{r-1}$ with $x_{r}$, as Salinas et al. (2020) define DeepAR. The alignment inside `neuralforecast`'s window code is not traced. {class}`prolearn.baselines.DeepARClassifier` wraps it.*
