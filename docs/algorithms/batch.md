# Batch prospective learner

## Algorithm: the batch learner

Trains from scratch on every sample so far at each checkpoint, and predicts every later step from the latest parameters.

**Input:**

- $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$: a stream
- $f(\cdot \mid \phi(t), x; \theta)$: a predictive distribution, for example from an MLP or gradient-boosted trees
- $\phi$: time features
- $\mathcal C$: checkpoints

**Output:**

- $\theta_{t}$ for each $t \in \mathcal C$: parameters
- $\hat y_{s}$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\theta_{t}$

initialize $\mathcal D_{1:0} \leftarrow \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: batch.perceive -->
<!-- step: batch.learn -->
<!-- step: batch.predict -->

> 1. **perceive ($h$):** `# SL: store (x_t, y_t), without t`
>     - $\mathcal D_{1:t} = (\mathcal D_{1:t-1}, \mathcal D_{t:t})$, with $\mathcal D_{t:t} = \left(\phi(t), x_{t}, y_{t}\right)$
> 2. **learn ($g$):** `# SL: same fit, with x alone`
>     - **if** $t \in \mathcal C$ **then** $\theta_{t} \leftarrow \mathrm{fit}(\mathcal D_{1:t})$
>     - **else** $\theta_{t} \leftarrow \theta_{t-1}$
> 3. **predict ($f$):** `# SL: predict from x alone`
>     - **for** $s = t + 1, t + 2, \ldots$ **do**
>         - $\hat y_{s} = \arg\max_{y} f(y \mid \phi(s),x_{s};\theta_{t})$
>     - **end for**

**end for**

## Algorithm: $\mathrm{fit}$

The learn ($g$) step's fit: $i^{\ast}$ iterations of $\mathrm{update}$ from starting parameters, with $i^{\ast}$ set by early stopping on held-out steps.

**Input:**

- $\mathcal D_{1:t}$: samples
- $v$: the held-out share
- $I$: the most iterations
- $Q$: patience
- $\delta$: tolerance
- a rule, prospective or classical

**Output:**

- $\theta$: parameters

<!-- step: batch.hold_out -->
<!-- step: batch.choose_epochs -->
<!-- step: batch.choose_iterations -->
<!-- step: batch.refit -->
<!-- step: batch.keep_best -->

> 1. **hold out:** $r \leftarrow \lceil v t \rceil$ steps. Train on $\mathcal D^{\mathrm{i}}$, the held-in samples, and hold out $\mathcal D^{\mathrm{o}}$ `# SL: draws samples, not steps`
>     - *prospective:* $\mathcal D^{\mathrm{i}} = \mathcal D_{1:t-r}$ and $\mathcal D^{\mathrm{o}} = \mathcal D_{t-r+1:t}$
>     - *classical:* $\mathcal D^{\mathrm{o}}$ holds the samples of $r$ steps drawn uniformly from $\lbrace 1, \ldots, t \rbrace$ without replacement, and $\mathcal D^{\mathrm{i}}$ holds the rest
> 2. **early stop:** `# SL: keep every iteration through the stop`
>     - $\theta^{(0)}$: initialize parameters
>     - **for** $i = 1, \ldots, I$ **do**
>         - $\theta^{(i)} \leftarrow \mathrm{update}(\theta^{(i-1)}, \mathcal D^{\mathrm{i}})$ `# e.g., using SGD for MLP or boosting for trees`
>         - $L_{i} \leftarrow \frac{1}{r} \sum_{(\phi, x, y) \in \mathcal D^{\mathrm{o}}} \ell(f(\cdot \mid \phi, x; \theta^{(i)}), y)$,
>         - $m_{i} \leftarrow \min_{i' \le i} L_{i'}$
>         - **if** $i \ge Q$ and $L_{i'} > m_{i'-1} - \delta$ for each $i' = i - Q + 1, \ldots, i$ **then break**
>     - **end for**, with $\bar I$ the last $i$ the loop ran
>     - $i^{\ast} \leftarrow \arg\min_{i \le \bar I} L_{i}$, the smallest on ties
> 3. **finish:**
>     - *prospective:* `# the held-out steps are the latest data, which the fit needs`
>         - $\theta$: initialize parameters
>         - **for** $i = 1, \ldots, i^{\ast}$ **do** $\theta \leftarrow \mathrm{update}(\theta, \mathcal D_{1:t})$ **end for**
>     - *classical:* $\theta \leftarrow \theta^{(i^{\ast})}$, the best trained on $\mathcal D^{\mathrm{i}}$

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"`, with {class}`prolearn.prospective.ProspectiveClassifier` around {class}`prolearn.nn.TorchMLPClassifier`, whose `fit` takes `early_stopping` (`"prospective"` or `"classical"`), `validation_fraction`, `tol`, `n_iter_no_change` and `max_iter`, or around {class}`prolearn.ensemble.HistGradientBoostingClassifier`, whose `fit` takes `early_stopping` (`"prospective"` or `"classical"`), `validation_fraction` and `max_iter`. The comments `# step: batch.perceive`, `# step: batch.learn`, `# step: batch.predict`, `# step: batch.hold_out`, `# step: batch.choose_epochs`, `# step: batch.choose_iterations`, `# step: batch.refit` and `# step: batch.keep_best` mark the steps.
