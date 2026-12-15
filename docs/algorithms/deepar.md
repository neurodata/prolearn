# DeepAR

DeepAR is an autoregressive recurrent forecaster (Salinas et al. 2020), from `neuralforecast`. It reads the labels $y_{r} \in \lbrace 0, 1\rbrace$ as a series over steps $r$, with $x_{r} \in \mathbb R$ as a known input, one value per step. At each checkpoint it trains from new parameters on the whole history, and forecasts each step's median.

(arch-deepar)=
## Architecture: DeepAR

```{image} architectures/deepar.svg
:alt: DeepAR, an LSTM that reads the last label and the current x and outputs a Student-t
:class: schematic
```

*__Figure 1.__ DeepAR is an LSTM that reads the last label and the current $x$, and outputs a Student-t over the current label. In the future it feeds back its own mean. prolearn clips the median, which equals the mean, to the interval from 0 to 1 and thresholds it at one half. Two sizes run: the `neuralforecast` default, with 200,072 weights, and a small one of 2,768, near Pro-MLP's size. The figure feeds $y_{r-1}$ with $x_{r}$, as Salinas et al. (2020) define DeepAR. The alignment inside `neuralforecast`'s window code is not traced. {class}`prolearn.baselines.DeepARClassifier` wraps it.*

At step $t \in \mathbb Z_{>0}$, DeepAR forecasts every step $s > t$ of a future at once, feeding back its own mean. With:

- $\mathrm{LSTM} : \mathbb R^{M} \times \mathbb R^{2} \times \Theta^{c} \to \mathbb R^{M}$: the LSTM, which takes its state, of size $M \in \mathbb Z_{>0}$, and a step's input to its next state, with parameters $\theta^{c} \in \Theta^{c}$
- $\bar z_{r} \in \mathbb R^{N}$: the output of its top layer at step $r$, with $N \in \mathbb Z_{>0}$ units, a part of its state $z_{r}$
- $W \in \mathbb R^{3 \times N}$ and $b \in \mathbb R^{3}$: the output layer, for the mean $\mu_{r}$ of a Student-t, and its scale and degrees of freedom before a softplus, $\tilde \sigma_{r}$ and $\tilde \nu_{r}$, all in $\mathbb R$
- $u_{r} \in \mathbb R$: the label the LSTM reads for step $r$
- $\theta = \left(\theta^{c}, W, b\right)$: the parameters

$$
\begin{array}{rcll}
u_{r} & = & y_{r} & r \le t \\
u_{r} & = & \mu_{r} & r > t \\
z_{r} & = & \mathrm{LSTM}(z_{r-1}, (u_{r-1}, x_{r}); \theta^{c}) & \\
(\mu_{r}, \tilde \sigma_{r}, \tilde \nu_{r}) & = & W \bar z_{r} + b &
\end{array}
$$

$$f(1 \mid s, x_{1:s}, y_{1:t}; \theta) = \min(1, \max(0, \mu_{s}))$$
