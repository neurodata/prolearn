# A forecaster as a classifier

A forecaster reads a series and its covariates and forecasts the series ahead. Here the series is the label, and the inputs are covariates: past ones over the history, known future ones over each continuation. A pretrained forecaster, such as Chronos-2, trains on nothing on the stream and reads the history in context. A trained forecaster, such as DeepAR, fits its weights to the history from new initial weights at each checkpoint. Either runs as a batch learner: at each checkpoint it reads the whole history again. Its code is `prolearn_worker.forecast.ForecasterModel` in `benchmarks/worker/`, outside the wheel, and each model's worker under `benchmarks/<name>/` supplies its training and its median forecast $Q$.

**Input:** a checkpoint $t$ and the history $\mathcal D_{1:t}$, with one sample at each step; rows to predict, $\left(s_{a}, x_{a}\right)$ for $a = 1, \ldots, A$, each continuation's rows in step order; a forecaster's median $Q$, and its initial weights $\vartheta_{0}$ if it trains

**Output:** a predicted label $\hat y_{a}$ for each row

<!-- step: forecaster.perceive -->
<!-- step: forecaster.train -->
<!-- step: forecaster.split -->
<!-- step: forecaster.forecast -->
<!-- step: forecaster.predict -->

1. **perceive:** keep the inputs $x_{1:t}$ and the labels as the series $u_{1:t}$, with $u_{r} = \mathbf 1\lbrace y_{r} = c_{1}\rbrace$ for $r = 1, \ldots, t$
2. **train:** for a trained forecaster, $\vartheta$ maximizes the sum over $r = 1, \ldots, t$ of $\log g_{\vartheta}(u_{r} \mid u_{r-L:r-1}, x_{r-L:r})$, fit from $\vartheta_{0}$, with $u_{r} = 0$ and $x_{r} = 0$ at steps $r < 1$. A pretrained forecaster keeps its weights `# a learner fits theta here, and a pretrained forecaster's weights stay fixed`
3. **split:** start a new continuation at each row $a > 1$ with $s_{a} \le s_{a-1}$, which gives the rows $\mathcal R_{1}, \ldots, \mathcal R_{K}$
4. **for** $k = 1, \ldots, K$ **do**
    1. **forecast:** $q^{(k)} = Q(u_{1:t}, x_{1:t}, \tilde x_{t+1:t+h_{k}})$, the median forecast of $u$ over the next $h_{k}$ steps given the past labels, the past inputs and the known inputs ahead, with $h_{k} = \max_{a \in \mathcal R_{k}} s_{a} - t$, and with $\tilde x_{s_{a}} = x_{a}$ for $a \in \mathcal R_{k}$ and $\tilde x_{r} = \varnothing$ at the other steps `# the inputs ahead are known covariates`
    2. **predict:** $p_{a} = \min(1, \max(0, q^{(k)}_{s_{a} - t}))$, and $\hat y_{a} = c_{1}$ if $p_{a} > 1/2$, else $c_{0}$, for each $a \in \mathcal R_{k}$
5. **end for**

At checkpoint 0 the history is empty, so nothing trains, $p_{a} = 1/2$ and $\hat y_{a} = c_{0}$ for every row, as an untrained learner predicts the first label on a tie. For the prospective risk, the $K$ continuations each start at step $t + 1$, so no input is missing. For the instantaneous risk at checkpoint $t$, the history ends at the previous checkpoint, so the steps between have no known inputs and enter as missing. Chronos-2 masks a missing input. DeepAR cannot, so it reads a missing input as 0. The forecasts of all $K$ continuations take one call to $Q$.

DeepAR reads the last $L$ steps of the history and forecasts the next step's distribution $g_{\vartheta}$, a Student-t. It feeds that distribution's mean back in as the next label, and repeats to step $t + h_{k}$. Its $Q$ is the median of each step's distribution, which for a Student-t is its mean, read exactly rather than from samples. Its paper feeds back sampled labels instead, and takes quantiles over the sampled paths. In training, windows that start before step 1 are padded with zeros, as the train step states.
