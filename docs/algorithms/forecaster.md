# A pretrained forecaster as a classifier

A pretrained forecaster, such as Chronos-2, reads a series and its covariates in context and forecasts the series ahead. It trains on nothing on the stream. Here the series is the label, and the inputs are covariates: past ones over the history, known future ones over each continuation. It runs as a batch learner: at each checkpoint it reads the whole history again. Its code is `prolearn_worker.forecast.ForecasterModel` in `benchmarks/worker/`, outside the wheel, and each model's worker under `benchmarks/<name>/` supplies its median forecast $Q$.

**Input:** a checkpoint $t$ and the history $\mathcal D_{1:t}$, with one sample at each step; rows to predict, $\left(s_{a}, x_{a}\right)$ for $a = 1, \ldots, A$, each continuation's rows in step order; a pretrained forecaster's median $Q$

**Output:** a predicted label $\hat y_{a}$ for each row

<!-- step: forecaster.perceive -->
<!-- step: forecaster.split -->
<!-- step: forecaster.forecast -->
<!-- step: forecaster.predict -->

1. **perceive:** keep the inputs $x_{1:t}$ and the labels as the series $u_{1:t}$, with $u_{r} = \mathbf 1\lbrace y_{r} = c_{1}\rbrace$ for $r = 1, \ldots, t$ `# a learner fits theta here, and the forecaster's weights stay fixed`
2. **split:** start a new continuation at each row $a > 1$ with $s_{a} \le s_{a-1}$, which gives the rows $\mathcal R_{1}, \ldots, \mathcal R_{K}$
3. **for** $k = 1, \ldots, K$ **do**
    1. **forecast:** $q^{(k)} = Q(u_{1:t}, x_{1:t}, \tilde x_{t+1:t+h_{k}})$, the median forecast of $u$ over the next $h_{k}$ steps given the past labels, the past inputs and the known inputs ahead, with $h_{k} = \max_{a \in \mathcal R_{k}} s_{a} - t$, and with $\tilde x_{s_{a}} = x_{a}$ for $a \in \mathcal R_{k}$ and $\tilde x_{r} = \varnothing$ at the other steps `# the inputs ahead are known covariates`
    2. **predict:** $p_{a} = \min(1, \max(0, q^{(k)}_{s_{a} - t}))$, and $\hat y_{a} = c_{1}$ if $p_{a} > 1/2$, else $c_{0}$, for each $a \in \mathcal R_{k}$
4. **end for**

At checkpoint 0 the history is empty, so $p_{a} = 1/2$ and $\hat y_{a} = c_{0}$ for every row, as an untrained learner predicts the first label on a tie. For the prospective risk, the $K$ continuations each start at step $t + 1$, so no input is missing. For the instantaneous risk at checkpoint $t$, the history ends at the previous checkpoint, so the steps between have no known inputs and enter as missing. The forecasts of all $K$ continuations take one call to $Q$.
