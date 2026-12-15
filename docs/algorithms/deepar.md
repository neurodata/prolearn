# DeepAR

DeepAR is an autoregressive recurrent forecaster (Salinas et al. 2020), from `neuralforecast`. It reads the labels as a series with $x$ as a known input, one value per step. At each checkpoint it trains from new parameters on the whole history, and forecasts each step's median.

(arch-deepar)=
## Architecture: DeepAR

```{image} architectures/deepar.svg
:alt: DeepAR, an LSTM that reads the last label and the current x and outputs a Student-t
:class: schematic
```

*__Figure 1.__ DeepAR is an LSTM that reads the last label and the current $x$, and outputs a Student-t over the next label. In the future it feeds back its own mean. prolearn clips the median, which equals the mean, to the interval from 0 to 1 and thresholds it at one half. Two sizes run: the `neuralforecast` default, with 200,072 weights, and a small one of 2,768, near Pro-MLP's size. The figure feeds $y_{r-1}$ with $x_{r}$, as Salinas et al. (2020) define DeepAR. The alignment inside `neuralforecast`'s window code is not traced. {class}`prolearn.baselines.DeepARClassifier` wraps it.*

The figure's symbols, with one input and two labels:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $x_{r} \in \mathbb R$, $y_{r} \in \lbrace 0, 1\rbrace$ | input and label at step $r$ |
| $v_{r} \in \mathbb R^{2}$ | the input of step $r$: the last label, or the last mean in the future, and $x_{r}$ |
| $\hat y_{t+\Delta} \in \lbrace 0, 1\rbrace$ | the predicted label at offset $\Delta \in \lbrace 1, \ldots, H\rbrace$ |
| $L \in \lbrace 1, 2\rbrace$, $d_{h} \in \lbrace 24, 128\rbrace$ | the number of LSTM layers, and each layer's width |
| $h_{r}, c_{r} \in \mathbb R^{d_{h}}$ | one layer's output and cell state. In (a), $h$ and $c$ stack all $L$ layers', in $\mathbb R^{L \times d_{h}}$ |
| $k_{r}, i_{r}, o_{r} \in (0, 1)^{d_{h}}$ | one layer's forget, input and output gates |
| $\tilde c_{r} \in (-1, 1)^{d_{h}}$ | one layer's candidate cell state |
| $W_{k}, W_{i}, W_{o}, W_{\tilde c} \in \mathbb R^{d_{h} \times (2 + d_{h})}$ | the first layer's weights. In the second layer they are in $\mathbb R^{d_{h} \times 2 d_{h}}$ |
| $W_{\mathrm{dec}} \in \mathbb R^{3 \times d_{h}}$ | weights from the top layer's output to the Student-t's three parameters |
| $\nu, \sigma \in \mathbb R_{>0}$, $\mu \in \mathbb R$ | the Student-t's degrees of freedom, scale and mean |
```
