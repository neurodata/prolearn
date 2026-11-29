# Online prospective learner

The learner updates its parameters at every step, on a buffer of its latest samples. With $\phi$ empty, it is online SGD.

**Input:** a stream $(x_t, y_t)$ for $t = 1, \ldots, T$; a predictive distribution $f(\cdot \mid \phi(t), x; \theta)$, for example from an MLP; time features $\phi$; a buffer size $m$; a step size $\eta$

**Output:** parameters $\theta_t$ at every $t$, and predictions $\hat y_{t+\Delta}$

initialize $\theta_0$, and $\mathcal M_0 \leftarrow \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: online.perceive -->
<!-- step: online.learn -->
<!-- step: online.predict -->

> 1. **perceive ($h$):** $\mathcal M_t \leftarrow$ the latest $m$ samples of $\mathcal M_{t-1} \cup \mathcal D_{t:t}$ `# SL: append (x_t, y_t)`
> 2. **learn ($g$):** $\theta_t \leftarrow \mathrm{partial\_fit}(\theta_{t-1}, \mathcal M_t)$ `# SL: same partial_fit, with x alone`
> 3. **predict ($f$):** for each later time $t + \Delta$, when $x_{t+\Delta}$ arrives, $\hat y_{t+\Delta} \leftarrow \mathrm{predict}(\theta_t, \phi(t+\Delta), x_{t+\Delta})$ `# SL: predict from x alone`

**end for**

$\mathrm{predict}(\theta, \phi(s), x)$ returns $\arg\max_y f(y \mid \phi(s), x; \theta)$.

For the MLP, $\mathrm{partial\_fit}$ is one SGD step of size $\eta$ on the mean of $\ell\big(f(\cdot \mid \phi(s), x; \theta), y\big)$ over $(\phi(s), x, y) \in \mathcal M_t$.

`# SL:` ordinary supervised learning has the same steps without time.

**Several samples, or none, at a step.** The buffer keeps the latest $\max(m, N_t)$ samples. A step with no new samples still updates, on the samples held. An empty buffer, as before the first sample, means no update.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop in online mode, with {class}`prolearn.prospective.ProspectiveClassifier` around {class}`prolearn.nn.TorchMLPClassifier`. The comments `# step: online.perceive`, `# step: online.learn` and `# step: online.predict` mark the steps.
