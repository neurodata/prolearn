# Transformer prospective learner

The Transformer learner runs the cycle of {doc}`the learner <learner>`, perceive ($h$), learn ($g$) and predict ($f$), and adds one step, infer ($u$), which keeps the latest $C$ samples as a context. Its predictive distribution reads that context. Each step's comment says how it differs from the same step of the learner. Its notation is in the Transformer section of {doc}`the notation <index>`.

The model inside $f$ is a Transformer. Each context sample is one token, and the query is one more token whose label is replaced by a learned embedding. Rotary attention sees each step $s$ as a timestamp, so the query sees its offset to every context sample. Two arms differ only in how time enters $f$: no time, with tokens in order alone, and rotary attention on the steps.

## Algorithm: the Transformer learner

Keeps the samples of its latest $m$ steps, each with its raw step, updates its parameters on them at its update steps, and predicts every later step from the latest parameters and the latest context. It runs in one of two modes. A *batch* learner keeps every sample and trains from scratch at each checkpoint. An *online* learner keeps its latest $m$ steps and takes one update from its last parameters at every step.

**Input:**

- $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$: a stream
- $f(\cdot \mid s, x, \mathcal K; \theta)$: a predictive distribution from a Transformer
- $C$: the context length
- $H$ and $w_{\Delta}$: the horizon and the offset weights
- a mode: batch or online
- $B$: the number of queries in an online update
- $m$: the buffer size. Batch: $m = t$. Online: $m = C + H + B$
- $\mathcal U$: the update steps. Batch: the checkpoints $\mathcal C$. Online: every step

**Output:**

- $\theta_{t}$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s}$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\theta_{t}$ and $\mathcal K_{t}$

initialize $\theta_{0}$, and $\mathcal D_{1:0} \gets \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: batch_transformer.perceive -->
<!-- step: batch_transformer.infer -->
<!-- step: batch_transformer.learn -->
<!-- step: batch_transformer.predict -->
<!-- step: online_transformer.perceive -->
<!-- step: online_transformer.infer -->
<!-- step: online_transformer.learn -->
<!-- step: online_transformer.predict -->

> 1. **perceive ($h$):** `# the learner keeps the time features of t, not t itself`
>     - $\mathcal D_{t-m+1:t} \gets$ $\left(\mathcal D_{t-m+1:t-1}, \mathcal D_{t:t}\right)$, with $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$
> 2. **infer ($u$):** `# the learner has no infer step`
>     - $\mathcal K_{t} \gets$ the last $C$ samples of $\mathcal D_{t-m+1:t}$
> 3. **learn ($g$):**
>     - **if** $t \in \mathcal U$ **then**
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{fit}(\theta, \mathcal D_{t-m+1:t})$ `# the learner's fit, with the update and held-out loss below. Batch: prospective rule. Online: no hold-out and one iteration, so one update`
>     - **else** $\theta_{t} \gets \theta_{t-1}$
> 4. **predict ($f$):** `# the learner predicts from its parameters alone`
>     - **for** $s = t + 1, t + 2, \ldots$ **do** $\hat y_{s} = \arg\max_{y}$ $f(y \mid s, x_{s}, \mathcal K_{t}; \theta_{t})$ **end for**

**end for**

With $m = t$, a batch learner fits on every sample so far, $\mathcal D_{1:t}$. Its context still moves at every step, so its predictions change between checkpoints as samples arrive.

**The batch update.** $\mathrm{update}(\theta, \mathcal S)$ is one epoch of gradient steps from $\theta$ on the loss below, with $t^{\prime}$ the last step of $\mathcal S$. It pairs each context $\mathcal K_{s}$ with each later sample up to $H$ steps ahead, as a query at that offset, weighted as the evaluation weights it. The pairs have the shape of the predict ($f$) step: a context that ends at some step, and a query some offset later.

$$\sum_{s = C}^{t^{\prime}-1} \ \sum_{\Delta = 1}^{\min(H, \, t^{\prime} - s)} w_{\Delta} \ \ell\big(f(\cdot \mid s+\Delta, x_{s+\Delta}, \mathcal K_{s}; \theta), \ y_{s+\Delta}\big)$$

Each gradient step draws a context $\mathcal K_{s}$ and several queries after it, scored in one forward pass.

**The batch held-out loss.** The fit holds out the last $r$ steps, and scores each held-out step up to $H$ steps after $t - r$ from the context $\mathcal K_{t-r}$ that ends the held-in steps. It weights each by its offset, in place of the learner's mean over the held-out samples:

$$L_{i} = \frac{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta} \, \ell\big(f(\cdot \mid t-r+\Delta, x_{t-r+\Delta}, \mathcal K_{t-r}; \theta^{(i)}), \ y_{t-r+\Delta}\big)}{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta}}$$

**The online update.** $\mathrm{update}(\theta, \mathcal S)$ is one gradient step from $\theta$ on the mean of the loss below over the last $B$ samples $s$ of $\mathcal S$:

$$\ell\big(f(\cdot \mid s, x_{s}, \mathcal K_{s - \Delta_{s}}; \theta), \ y_{s}\big)$$

Each $\Delta_{s} \le H$ is drawn with probability proportional to $w_{\Delta}$, among the offsets $\mathcal S$ holds. The buffer holds $C + H + B$ steps so that each query can take a context that ends up to $H$ steps before it.

**Edge cases.** With $C$ or fewer samples, $\theta_{t}$ stays at $\theta_{0}$. A batch fit with no held-out step within $H$ of positive weight trains on all of $\mathcal S$ to a plateau in its training loss. An online query with no full context is left out, and with none left the update takes no step.

**Several samples, or none, at a step.** $\mathcal K_{t}$ holds the latest $C$ samples, whatever steps they come from. The batch loss sums over every sample at step $s + \Delta$, and the held-out loss averages the samples of a step before weighting it. Online, the buffer counts samples, and a step with no new samples still takes one update on those held.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"` or `mode="online"`, around {class}`prolearn.nn.TorchTransformerClassifier`. Its `fit` takes `early_stopping`, `validation_fraction`, `tol`, `n_iter_no_change` and `max_iter`, and `n_queries` is $B$. Online, its `buffer_size` is $C + H + B$. The comments `# step: batch_transformer.perceive`, `# step: batch_transformer.infer`, `# step: batch_transformer.learn` and `# step: batch_transformer.predict`, and the same four for `online_transformer`, mark the steps.
