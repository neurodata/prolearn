# Online prospective learner

## Algorithm: the online learner

Updates its parameters at every step, on a buffer of its latest samples, and predicts every later step from the latest parameters.

**Input:**

- $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$: a stream
- $f(\cdot \mid \phi(t), x; \theta)$: a predictive distribution, for example from an MLP or an adaptive random forest (ARF)
- $\phi$: time features
- $m$: the buffer size

**Output:**

- $\theta_{t}$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s}$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\theta_{t}$

initialize $\theta_{0}$, and $\mathcal M_{0} \leftarrow \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: online.perceive -->
<!-- step: online.learn -->
<!-- step: online.predict -->

> 1. **perceive ($h$):** `# SL: store (x_t, y_t), without t`
>     - $\mathcal M_{t} \leftarrow$ the last $m$ samples of $\left(\mathcal M_{t-1}, \mathcal D_{t:t}\right)$, with $\mathcal D_{t:t} = \left(\phi(t), x_{t}, y_{t}\right)$
> 2. **learn ($g$):** `# SL: same partial_fit, with x alone`
>     - $\theta_{t} \leftarrow \mathrm{partial\_fit}(\theta_{t-1}, \mathcal M_{t})$
> 3. **predict ($f$):** `# SL: predict from x alone`
>     - **for** $s = t + 1, t + 2, \ldots$ **do**
>         - $\hat y_{s} = \arg\max_{y} f(y \mid \phi(s),x_{s};\theta_{t})$
>     - **end for**

**end for**

For ARF, $m = 1$, and $\mathrm{partial\_fit}$ takes each new sample once. ARF bags 100 Hoeffding trees. Each tree takes the sample with a weight drawn from Poisson(6), and splits a leaf after 50 samples when a Hoeffding bound allows. A tree is replaced by a background tree when ADWIN detects drift in its errors. Each tree reads a random $\sqrt{d}$ of the $d$ features at each split. Prediction takes the trees' vote, weighted by each tree's accuracy. These are River's defaults, with 100 trees in place of 10.

## Algorithm: $\mathrm{partial\_fit}$ for the MLP

The learn ($g$) step's update: $i^{\ast}$ iterations of $\mathrm{update}$ from $\theta_{t-1}$ on the whole buffer, with $i^{\ast}$ set by early stopping on held-out samples. An iteration is one AdaGrad step.

**Input:**

- $\theta_{t-1}$: parameters, with AdaGrad's sums of squared gradients
- $\mathcal M_{t}$: the buffer, $B$ samples in step order
- $v$: the held-out share, 0.2
- $I$: the most iterations, 10
- a rule, prospective or classical

**Output:**

- $\theta_{t}$: parameters, with AdaGrad's sums of squared gradients

<!-- step: online.hold_out -->
<!-- step: online.choose_steps -->
<!-- step: online.refit -->

> 1. **hold out:** $r \leftarrow \lceil v B \rceil$ samples. Train on $\mathcal D^{\mathrm{i}}$, the held-in samples, and hold out $\mathcal D^{\mathrm{o}}$
>     - *prospective:* $\mathcal D^{\mathrm{o}}$ holds the last $r$ samples of $\mathcal M_{t}$, and $\mathcal D^{\mathrm{i}}$ holds the rest
>     - *classical:* $\mathcal D^{\mathrm{o}}$ holds $r$ samples of $\mathcal M_{t}$ drawn uniformly without replacement, and $\mathcal D^{\mathrm{i}}$ holds the rest
> 2. **early stop:** `# SL: no patience, so every iteration runs`
>     - $\theta^{(0)} \leftarrow \theta_{t-1}$ `# starts from the last parameters, not from scratch`
>     - **for** $i = 0, 1, \ldots, I$ **do**
>         - **if** $i \ge 1$ **then** $\theta^{(i)} \leftarrow \mathrm{update}(\theta^{(i-1)}, \mathcal D^{\mathrm{i}})$
>         - $L_{i} \leftarrow \frac{1}{r} \sum_{(\phi, x, y) \in \mathcal D^{\mathrm{o}}} \ell(f(\cdot \mid \phi, x; \theta^{(i)}), y)$
>     - **end for**
>     - $i^{\ast} \leftarrow \arg\min_{0 \le i \le I} L_{i}$, the smallest on ties
> 3. **finish:** `# both rules learn from the held-out samples too`
>     - $\theta_{t} \leftarrow \theta_{t-1}$
>     - **for** $i = 1, \ldots, i^{\ast}$ **do** $\theta_{t} \leftarrow \mathrm{update}(\theta_{t}, \mathcal M_{t})$ **end for**

Here $\mathrm{update}(\theta, \mathcal S)$ takes one AdaGrad step on the mean of $\ell$ over $\mathcal S$, with step size $\eta = 0.1$, weight decay $\lambda = 10^{-5}$ and offset $\epsilon = 10^{-10}$. It also adds the step's squared gradients to the sums that $\theta$ carries. The early stop's iterations are discarded, so the finish starts again from $\theta_{t-1}$ and its sums. Each result file counts the early stop's iterations as well as the finish's.

Without early stopping, or when $B - r < 1$, as at $t = 1$, $\mathrm{partial\_fit}$ takes one $\mathrm{update}$ on $\mathcal M_{t}$.

`# SL:` ordinary supervised learning has the same steps without time.

**Several samples, or none, at a step.** The buffer keeps the latest $\max(m, N_{t})$ samples. A step with no new samples still updates, on the samples held. An empty buffer, as before the first sample, means no update. Samples are held out one by one, even when a step has several.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop in online mode, with {class}`prolearn.prospective.ProspectiveClassifier` around {class}`prolearn.nn.TorchMLPClassifier`, built with `solver="adagrad"` and `learning_rate_init=0.1`. Its `partial_fit` takes `early_stopping` (`"prospective"` or `"classical"`), `validation_fraction` and `max_partial_fit_steps`. The comments `# step: online.perceive`, `# step: online.learn`, `# step: online.predict`, `# step: online.hold_out`, `# step: online.choose_steps` and `# step: online.refit` mark the steps. For ARF, it wraps {class}`prolearn.benchmarks.ARFClassifier` instead.
