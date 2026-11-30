# Online prospective learner

The learner updates its parameters at every step, on a buffer of its latest samples.

**Input:** a stream $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$; a predictive distribution $f(\cdot \mid \phi(t), x; \theta)$, for example from an MLP or an adaptive random forest (ARF); time features $\phi$; a buffer size $m$; a step size $\eta$

**Output:** parameters $\theta_{t}$ at every $t$, and predictions $\hat y_{t+\Delta}$

initialize $\theta_{0}$, and $\mathcal M_{0} \leftarrow \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: online.perceive -->
<!-- step: online.learn -->
<!-- step: online.predict -->

> 1. **perceive ($h$):** $\mathcal M_{t} \leftarrow$ the latest $m$ samples of $\mathcal M_{t-1} \cup \mathcal D_{t:t}$ `# SL: append (x_t, y_t)`
> 2. **learn ($g$):** $\theta_{t} \leftarrow \mathrm{partial\_fit}(\theta_{t-1}, \mathcal M_{t})$ `# SL: same partial_fit, with x alone`
> 3. **predict ($f$):** for each later time $t + \Delta$, when $x_{t+\Delta}$ arrives, $\hat y_{t+\Delta} \leftarrow \mathrm{predict}(\theta_{t}, \phi(t+\Delta), x_{t+\Delta})$ `# SL: predict from x alone`

**end for**

$\mathrm{predict}(\theta, \phi(s), x)$ returns $\arg\max_{y} f(y \mid \phi(s), x; \theta)$.

For the MLP, $\mathrm{partial\_fit}$ without early stopping is one epoch of SGD over the buffer: with a buffer of 8 and minibatches of 32, one step. The step minimizes the mean over the buffer of $\ell(f(\cdot \mid \phi(s), x; \theta), y)$. Its size follows scikit-learn's `invscaling` schedule with a floor, $\eta = \max(\eta_{\min}, \eta_{0} / \sqrt{n + 1})$, where $n$ counts the samples seen by earlier steps, $\eta_{0} = 0.3$ and $\eta_{\min} = 0.01$. The floor keeps the learner adapting when the target changes.

**The MLP's partial fit with early stopping.** It chooses how many SGD steps to take on each update, under one of two rules. **Input:** parameters $\theta_{t-1}$; the buffer $\mathcal M_{t}$ of $B$ samples, in step order; the held-out share $v$, 0.2; the most search steps $K$, 10; a rule, prospective or classical. **Output:** parameters $\theta_{t}$. A step where the rules differ says what each does.

<!-- step: online.hold_out -->
<!-- step: online.choose_steps -->
<!-- step: online.refit -->

> 1. **hold out:** $r \leftarrow \lceil v B \rceil$ samples of $\mathcal M_{t}$ form $\mathcal V$, and the others form $\mathcal A$. With $B = 8$, $r = 2$
>     - *prospective:* the latest $r$ samples, which stand in for the future
>     - *classical:* $r$ samples drawn at random
> 2. **choose the steps:** $\theta^{(0)} \leftarrow \theta_{t-1}$, and $L_{0}$ is the mean over $\mathcal V$ of $\ell(f(\cdot \mid \phi(s), x; \theta^{(0)}), y)$. For $k = 1, \ldots, K$:
>     1. take one SGD step from $\theta^{(k-1)}$ on the mean over $\mathcal A$ of $\ell(f(\cdot \mid \phi(s), x; \theta), y)$, giving $\theta^{(k)}$
>     2. evaluate $L_{k}$, the mean over $\mathcal V$ of $\ell(f(\cdot \mid \phi(s), x; \theta^{(k)}), y)$
>
>     Then $k^{\ast}$ is the least $k$ with the least $L_{k}$, possibly 0.
> 3. **refit:** $\theta_{t} \leftarrow \theta_{t-1}$, then $k^{\ast}$ SGD steps on the mean over $\mathcal M_{t}$ of $\ell(f(\cdot \mid \phi(s), x; \theta), y)$ `# without early stopping: one step, always`

The search and the refit both start from the optimizer's state after step $t - 1$, momentum included. The step-size schedule counts only the refit's samples. Each result file counts the search's steps as well as the refit's. When $B - r < 1$, as at $t = 1$, nothing is left to train on, so $\mathrm{partial\_fit}$ takes one SGD step on $\mathcal M_{t}$. Samples are held out one by one, even when a step has several.

**For ARF,** $m = 1$: $\mathrm{partial\_fit}$ takes each new sample once. ARF bags 100 Hoeffding trees. Each tree takes the sample with a weight drawn from Poisson(6), and splits a leaf after 50 samples when a Hoeffding bound allows. A tree is replaced by a background tree when ADWIN detects drift in its errors. Each tree reads a random $\sqrt{d}$ of the $d$ features at each split. $\mathrm{predict}$ takes the trees' vote, weighted by each tree's accuracy. These are River's defaults, with 100 trees in place of 10.

`# SL:` ordinary supervised learning has the same steps without time.

**Several samples, or none, at a step.** The buffer keeps the latest $\max(m, N_{t})$ samples. A step with no new samples still updates, on the samples held. An empty buffer, as before the first sample, means no update.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop in online mode, with {class}`prolearn.prospective.ProspectiveClassifier` around {class}`prolearn.nn.TorchMLPClassifier`, whose `partial_fit` takes `early_stopping` (`"prospective"` or `"classical"`), `validation_fraction` and `max_partial_fit_steps`. The comments `# step: online.perceive`, `# step: online.learn`, `# step: online.predict`, `# step: online.hold_out`, `# step: online.choose_steps` and `# step: online.refit` mark the steps. For ARF, it wraps {class}`prolearn.benchmarks.ARFClassifier` instead.
