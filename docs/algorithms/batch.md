# Batch prospective learner

The learner trains from scratch on every sample so far, at each checkpoint, and keeps those parameters until the next one. With $\phi$ empty, it is Follow-the-Leader.

**Input:** a stream $(x_t, y_t)$ for $t = 1, \ldots, T$; a predictive distribution $f(\cdot \mid \phi(t), x; \theta)$, for example from an MLP; time features $\phi$; checkpoints $\mathcal C$

**Output:** parameters $\theta_t$ at each checkpoint, and predictions $\hat y_{t+\Delta}$

initialize $\mathcal D_{1:0} \leftarrow \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: batch.perceive -->
<!-- step: batch.learn -->
<!-- step: batch.predict -->

> 1. **perceive ($h$):** $\mathcal D_{1:t} \leftarrow \mathcal D_{1:t-1} \cup \mathcal D_{t:t}$ `# SL: store (x_t, y_t), without t`
> 2. **learn ($g$):** **if** $t \in \mathcal C$ **then** $\theta_t \leftarrow \mathrm{fit}(\mathcal D_{1:t})$, **else** $\theta_t \leftarrow \theta_{t-1}$ `# SL: same fit, with x alone`
> 3. **predict ($f$):** for each later time $t + \Delta$, when $x_{t+\Delta}$ arrives, $\hat y_{t+\Delta} \leftarrow \mathrm{predict}(\theta_t, \phi(t+\Delta), x_{t+\Delta})$ `# SL: predict from x alone`

**end for**

$\mathrm{predict}(\theta, \phi(s), x)$ returns $\arg\max_y f(y \mid \phi(s), x; \theta)$.

$\mathrm{fit}$ trains from scratch on $\mathcal D_{1:t}$. For the MLP, it minimizes the mean of $\ell\big(f(\cdot \mid \phi(s), x; \theta), y\big)$ over $(\phi(s), x, y) \in \mathcal D_{1:t}$ by minibatch SGD. An epoch is one pass over $\mathcal D_{1:t}$. Training stops when the mean training loss of an epoch has not fallen at least $10^{-4}$ below the best so far for 10 epochs in a row, or after 100 epochs. The tolerance, the patience of 10 and the cap of 100 are hyperparameters, and each result file records the epochs used.

Before the first sample, $\mathcal D_{1:t}$ is empty, so no fit is made and $\theta_t$ stays $\theta_0$.

**Several samples, or none, at a step.** Step $t$ then has $N_t$ samples, indexed $n = 1, \ldots, N_t$. $\mathcal D_{t:t}$ holds all of them, and each later sample gets its own prediction.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"`, with {class}`prolearn.prospective.ProspectiveClassifier` around {class}`prolearn.nn.TorchMLPClassifier`, whose `fit` stops as above with `tol`, `n_iter_no_change` and `max_iter`. The comments `# step: batch.perceive`, `# step: batch.learn` and `# step: batch.predict` mark the steps.
