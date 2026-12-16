# DeepAR

DeepAR is an autoregressive recurrent forecaster (Salinas et al. 2020), from `neuralforecast`. It reads the labels $y_{r} \in \lbrace 0, 1\rbrace$ as a series over steps $r$, with $x_{r} \in \mathbb R$ as a known input, one value per step. At each checkpoint it trains from new parameters on the whole history, and forecasts each step's median.

(arch-deepar)=
## Architecture

Perceive ($h$) reads each step's label and input. Think ($g$) is the LSTM, a recurrent network like {doc}`the GRU <gru>`, {ref}`drawn in full below <lstm-layer>`. Its state $z_{r}$ is the internal representation, which it updates once per step. Past the last known label it loops on its own forecasts, which pass through the output layer and back. Decide ($f$) reads the forecast at the query's step.

```{image} architectures/deepar.svg
:alt: DeepAR, an LSTM that reads the last label and the current x, then its own mean in the forecast
:class: schematic
```

*DeepAR reads the last label and the current $x_{r}$ at each step, and its state $z_{r}$ (blue) carries the history. The output layer $W, c$ gives a Student-t over the label, and the figure follows its mean, $\mu_{r}$. Past the last known label, the mean stands in for it. prolearn clips the median, which equals the mean, to the interval from 0 to 1, and thresholds it at one half. Training maximizes the likelihood of the known labels, on windows of 100 steps. DeepAR has one layer of 24 units and 2,768 weights, near Pro-MLP's size. DeepAR (large) has the `neuralforecast` default of two layers of 128, and 200,072 weights. The figure feeds $y_{r-1}$ with $x_{r}$, as Salinas et al. (2020) define DeepAR. The alignment inside `neuralforecast`'s window code is not traced. {class}`prolearn.baselines.DeepARClassifier` wraps it.*

At step $t \in \mathbb Z_{>0}$, the network forecasts every step $s > t$ of a future at once, feeding back its own mean. With:

- $D_{\bar z} \in \mathbb Z_{>0}$: the # of units in the top LSTM layer. Here $D_{\bar z} = 24$
- $D_{z} \in \mathbb Z_{>0}$: the size of the LSTM's state, its units' outputs and memory cells over all layers. Here $D_{z} = 48$
- $\mathrm{LSTM} : \mathbb R^{D_{z}} \times \mathbb R^{2} \to \mathbb R^{D_{z}}$: the LSTM, which takes its state and a step's input to its next state
- $\bar z_{r} \in \mathbb R^{D_{\bar z}}$: the output of its top layer at step $r$, a part of its state $z_{r}$
- $W \in \mathbb R^{3 \times D_{\bar z}}$ and $c \in \mathbb R^{3}$: the output layer, for the mean $\mu_{r}$ of a Student-t, and its scale and degrees of freedom before a softplus, $\tilde \sigma_{r}$ and $\tilde \nu_{r}$, all in $\mathbb R$
- $\tilde y_{r} \in \mathbb R$: the label the LSTM reads for step $r$
- $\theta$: the parameters, which are the LSTM's weights, $W$ and $c$

$$
\begin{array}{rclll}
\tilde y_{r} & = & y_{r} & \in \mathbb R & r \le t \\
\tilde y_{r} & = & \mu_{r} & \in \mathbb R & r > t \\
z_{r} & = & \mathrm{LSTM}(z_{r-1}, (\tilde y_{r-1}, x_{r})) & \in \mathbb R^{D_{z}} & \\
(\mu_{r}, \tilde \sigma_{r}, \tilde \nu_{r}) & = & W \bar z_{r} + c & \in \mathbb R^{3} & \\
f(1 \mid \bar z_{s}; \theta) & = & \min(1, \max(0, \mu_{s})) & \in [0, 1] &
\end{array}
$$

(lstm-layer)=
**Inside the LSTM.** Each layer carries two vectors from step to step: its output $\bar z$ and a memory $m$. Together they are the layer's part of the state $z_{r}$. At each step it reads an input $v$, which is $(\tilde y_{r-1}, x_{r})$ in the first layer and the layer below's output in the others. The forget gate $\alpha$ sets how much of the old memory stays. The write gate $\beta$ sets how much of the new candidate $\tilde m$ is added. The output gate $\gamma$ sets how much of the memory shows in the output. With $D$ units in the layer:

$$
\begin{array}{rcll}
\alpha & = & \sigma(W_{\alpha} (v, \bar z) + c_{\alpha}) & \in (0, 1)^{D} \\
\beta & = & \sigma(W_{\beta} (v, \bar z) + c_{\beta}) & \in (0, 1)^{D} \\
\gamma & = & \sigma(W_{\gamma} (v, \bar z) + c_{\gamma}) & \in (0, 1)^{D} \\
\tilde m & = & \tanh(W_{m} (v, \bar z) + c_{m}) & \in (-1, 1)^{D} \\
m^{\prime} & = & \alpha \odot m + \beta \odot \tilde m & \in \mathbb R^{D} \\
\bar z^{\prime} & = & \gamma \odot \tanh(m^{\prime}) & \in (-1, 1)^{D}
\end{array}
$$

where $\sigma$ is the logistic function and $\odot$ multiplies elementwise.

```{image} architectures/lstm_layer.svg
:alt: One layer of the LSTM at one step, with a forget gate, a write gate, an output gate and a memory
:class: schematic
```

*One layer of one LSTM box above, at one step. The GRU has one vector and two gates, where the LSTM has two vectors and three gates.*
