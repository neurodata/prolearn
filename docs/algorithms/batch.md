# Batch prospective learner

The learner trains from scratch on every sample so far, at each checkpoint, and keeps those parameters until the next one.

**Input:** a stream $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$; a predictive distribution $f(\cdot \mid \phi(t), x; \theta)$, for example from an MLP or gradient-boosted trees; time features $\phi$; checkpoints $\mathcal C$

**Output:** parameters $\theta_{t}$ at each checkpoint, and predictions $\hat y_{t+\Delta}$

initialize $\mathcal D_{1:0} \leftarrow \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: batch.perceive -->
<!-- step: batch.learn -->
<!-- step: batch.predict -->

> 1. **perceive ($h$):** $\mathcal D_{1:t}$ is $\mathcal D_{1:t-1}$ with the samples $\mathcal D_{t:t}$ added `# SL: store (x_t, y_t), without t`
> 2. **learn ($g$):** **if** $t \in \mathcal C$ **then** $\theta_{t} \leftarrow \mathrm{fit}(\mathcal D_{1:t})$, **else** $\theta_{t} \leftarrow \theta_{t-1}$ `# SL: same fit, with x alone`
> 3. **predict ($f$):** for each later time $t + \Delta$, when $x_{t+\Delta}$ arrives, $\hat y_{t+\Delta}$ is the most probable label under $f(\cdot \mid \phi(t+\Delta), x_{t+\Delta}; \theta_{t})$ `# SL: predict from x alone`

**end for**

$\mathrm{predict}(\theta, \phi(s), x)$ returns $\arg\max_{y} f(y \mid \phi(s), x; \theta)$.

$\mathrm{fit}$ trains from scratch on $\mathcal D_{1:t}$ with early stopping, under one of two rules. The prospective rule chooses how long to train by the loss on the latest steps, then trains that long on every sample. The classical rule, scikit-learn's, holds out steps drawn at random and keeps the best fit on the rest. The MLP and the trees take either rule. The trees count trees instead of epochs.

**The fit for an MLP.** **Input:** samples $\mathcal D_{1:t}$; the held-out share $v$, 0.2; the most epochs $E$, 100; patience $Q$, 10; tolerance $\delta = 10^{-4}$; a rule, prospective or classical. **Output:** parameters $\theta$. A step where the rules differ says what each does.

<!-- step: batch.hold_out -->
<!-- step: batch.choose_epochs -->
<!-- step: batch.refit -->
<!-- step: batch.keep_best -->

> 1. **hold out:** $r \leftarrow \lceil v t \rceil$ steps, whose samples form $\mathcal V$. The samples of the other steps form $\mathcal A$
>     - *prospective:* the latest $r$ steps, $t - r + 1$ through $t$, which stand in for the future
>     - *classical:* $r$ steps drawn at random from $\lbrace 1, \ldots, t \rbrace$ `# SL: scikit-learn draws samples, not steps`
> 2. **choose the epochs:** from new weights $\theta^{(0)}$, for $e = 1, \ldots, E$:
>     1. take one epoch of SGD from $\theta^{(e-1)}$ on the mean over $\mathcal A$ of $\ell(f(\cdot \mid \phi(s), x_{s}; \theta), y_{s})$, giving $\theta^{(e)}$
>     2. evaluate $L_{e}$, the mean over the held-out steps of each step's mean of $\ell(f(\cdot \mid \phi(s), x_{s}; \theta^{(e)}), y_{s})$
>     3. stop if $L_{e}$ has not fallen at least $\delta$ below the least earlier $L$ for $Q$ epochs in a row
>
>     Then $e^{\ast}$ is the epoch with the least $L_{e}$.
> 3. **finish:**
>     - *prospective:* refit. $\theta \leftarrow$ new weights, trained for $e^{\ast}$ epochs on the mean over $s \le t$ of $\ell(f(\cdot \mid \phi(s), x_{s}; \theta), y_{s})$ `# the held-out steps are the latest data, which the fit needs`
>     - *classical:* keep the best. $\theta \leftarrow \theta^{(e^{\ast})}$, trained on $\mathcal A$ alone, as scikit-learn keeps it

When $t - r < 1$, as at $t = 1$, nothing is left to train on, so $\mathrm{fit}$ trains on all of $\mathcal D_{1:t}$ until the training loss has not fallen at least $\delta$ below its least for $Q$ epochs in a row, or for $E$ epochs. Only steps that have samples count: with several samples at a step, or none, $r$ is a share of the steps that have samples, and a held-out step's loss is the mean over its samples. Each result file records the fit's epochs: $e^{\ast}$ under either rule.

**The fit for gradient-boosted trees.** **Input:** samples $\mathcal D_{1:t}$; the held-out share $v$, 0.2; the most boosting iterations $I$, 100; a rule, prospective or classical. **Output:** parameters $\theta$, where $\theta^{(i)}$ denotes the first $i$ boosted trees of a fit. A step where the rules differ says what each does.

<!-- step: batch.choose_iterations -->

> 1. **hold out:** $r \leftarrow \lceil v t \rceil$ steps, whose samples form $\mathcal V$. The samples of the other steps form $\mathcal A$
>     - *prospective:* the latest $r$ steps, $t - r + 1$ through $t$
>     - *classical:* $r$ steps drawn at random from $\lbrace 1, \ldots, t \rbrace$ `# SL: scikit-learn draws 10% of samples, stratified by label`
> 2. **choose the iterations:** boost $I$ trees on $\mathcal A$, giving $\theta^{(1)}, \ldots, \theta^{(I)}$. For each $i = 1, \ldots, I$, evaluate $L_{i}$, the mean over the held-out steps of each step's mean of $\ell(f(\cdot \mid \phi(s), x_{s}; \theta^{(i)}), y_{s})$. Then $i^{\ast} = \arg\min_{i} L_{i}$ `# SL: scikit-learn stops on patience and keeps every tree through the stop`
> 3. **finish:**
>     - *prospective:* refit. $\theta \leftarrow$ a new fit of $i^{\ast}$ trees on $\mathcal D_{1:t}$
>     - *classical:* keep the best. $\theta \leftarrow \theta^{(i^{\ast})}$, the first $i^{\ast}$ trees of the fit on $\mathcal A$

Here $\ell$ is the log loss. Ties in $L_{i}$ go to the smallest $i$. When $t - r < 1$, $\mathrm{fit}$ boosts $I$ trees on all of $\mathcal D_{1:t}$. Samples with a single label grow no trees, and $f$ gives that label probability 1. Each tree is grown by scikit-learn's histogram gradient boosting at its defaults, including at least 20 samples per leaf, so below 40 samples every tree is a single leaf and $f$ predicts the training label frequencies. The trees read $\phi(s)$ and $x_{s}$ as they are, with no standardizing. Each result file records $i^{\ast}$ as the fit's epochs.

Before the first sample, $\mathcal D_{1:t}$ is empty, so no fit is made and $\theta_{t}$ stays $\theta_{0}$.

**Several samples, or none, at a step.** Step $t$ then has $N_{t}$ samples, indexed $n = 1, \ldots, N_{t}$. $\mathcal D_{t:t}$ holds all of them, and each later sample gets its own prediction.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"`, with {class}`prolearn.prospective.ProspectiveClassifier` around {class}`prolearn.nn.TorchMLPClassifier`, whose `fit` takes `early_stopping` (`"prospective"` or `"classical"`), `validation_fraction`, `tol`, `n_iter_no_change` and `max_iter`, or around {class}`prolearn.ensemble.HistGradientBoostingClassifier`, whose `fit` takes `early_stopping` (`"prospective"` or `"classical"`), `validation_fraction` and `max_iter`. The comments `# step: batch.perceive`, `# step: batch.learn`, `# step: batch.predict`, `# step: batch.hold_out`, `# step: batch.choose_epochs`, `# step: batch.choose_iterations`, `# step: batch.refit` and `# step: batch.keep_best` mark the steps.
