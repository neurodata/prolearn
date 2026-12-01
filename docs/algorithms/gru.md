# GRU learner

The GRU learner runs the cycle of {doc}`the Transformer learner <transformer>`: perceive ($h$), infer ($u$), learn ($g$) and predict ($f$). It keeps the same context, draws the same training pairs, and takes the same updates and held-out loss. Only the predictive distribution $f$ differs. A GRU reads the context in place of a Transformer, and nothing gives it the step of any sample. The offset from the context's latest sample to the query is its only clock. Each step's comment says how it differs from the same step of the Transformer learner. Its notation is in the GRU section of {doc}`the notation <index>`.

**The predictive distribution.** Write the context $\mathcal K$ oldest first, as samples $\left(x_{(i)}, y_{(i)}\right)$ for $i = 1, \ldots, C$. Its raw steps are dropped. With $\mathbf h_{0} = 0$, the GRU reads one sample at a time:

$$\mathbf h_{i} = \mathrm{GRU}_{\theta}\big(\mathbf h_{i-1}, \ \left(x_{(i)}, e(y_{(i)})\right)\big), \qquad i = 1, \ldots, C,$$

with $e(y)$ the one-hot vector of label $y$. Let $\tau$ be the step of the context's latest sample, or 0 for an empty context. A query at step $s > \tau$ with input $x$ sits $\Delta = s - \tau$ steps after it. A head $v_{\theta}$ joins the final state, the query's input and a learned embedding of the offset, one for each $\Delta$ from 1 to $H$. An offset past $H$ takes the embedding of $H$:

$$f(\cdot \mid s, x, \mathcal K; \theta) = \mathrm{softmax}\big(v_{\theta}(\mathbf h_{C}, x, \min(\Delta, H))\big)$$

The GRU runs once per context. Every query on that context reuses $\mathbf h_{C}$.

The offset counts from the latest sample, not from the step at which the context ends. The two differ after steps with no samples, which the learner never sees. Counting from the latest sample measures $\Delta$ the same way in training and prediction.

One arm, with no time input, runs in batch and online modes: GRU and OGRU. It sees the order of its context and the query's offset, but no step. So it sits between TF, which sees order alone, and RoPE-TF, which sees each context sample's step relative to the query.

## Algorithm: the GRU learner

Keeps the samples of its latest $m$ steps, each with its raw step, updates its parameters on them at its update steps, and predicts every later step from the latest parameters and the latest context. It runs in one of two modes. A *batch* learner keeps every sample and trains from scratch at each checkpoint. An *online* learner keeps its latest $m$ steps and takes one update from its last parameters at every step.

**Input:**

- $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$: a stream
- $f(\cdot \mid s, x, \mathcal K; \theta)$: a predictive distribution from a GRU, as above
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

<!-- step: batch_gru.perceive -->
<!-- step: batch_gru.infer -->
<!-- step: batch_gru.learn -->
<!-- step: batch_gru.predict -->
<!-- step: online_gru.perceive -->
<!-- step: online_gru.infer -->
<!-- step: online_gru.learn -->
<!-- step: online_gru.predict -->

> 1. **perceive ($h$):** `# same as the Transformer learner`
>     - $\mathcal D_{t-m+1:t} \gets$ $\left(\mathcal D_{t-m+1:t-1}, \mathcal D_{t:t}\right)$, with $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$
> 2. **infer ($u$):** `# same as the Transformer learner`
>     - $\mathcal K_{t} \gets$ the last $C$ samples of $\mathcal D_{t-m+1:t}$
> 3. **learn ($g$):** `# same as the Transformer learner, with the GRU's f`
>     - **if** $t \in \mathcal U$ **then**
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{fit}(\theta, \mathcal D_{t-m+1:t})$, with the update and held-out loss below. Batch: prospective rule. Online: no hold-out and one iteration, so one update
>     - **else** $\theta_{t} \gets \theta_{t-1}$
> 4. **predict ($f$):** `# the Transformer learner's query sees steps through rotary attention or time features. Here it sees only its offset from the context's latest sample`
>     - **for** $s = t + 1, t + 2, \ldots$ **do** $\hat y_{s} = \arg\max_{y}$ $f(y \mid s, x_{s}, \mathcal K_{t}; \theta_{t})$ **end for**

**end for**

With $m = t$, a batch learner fits on every sample so far, $\mathcal D_{1:t}$. Its context still moves at every step, so its predictions change between checkpoints as samples arrive.

**The batch update.** $\mathrm{update}(\theta, \mathcal S)$ is one epoch of gradient steps from $\theta$ on the loss below, with $t^{\prime}$ the last step of $\mathcal S$. It pairs each context $\mathcal K_{s}$ with each later sample up to $H$ steps ahead, weighted as the evaluation weights its offset.

$$\sum_{s = C}^{t^{\prime}-1} \ \sum_{\Delta = 1}^{\min(H, \, t^{\prime} - s)} w_{\Delta} \ \ell\big(f(\cdot \mid s+\Delta, x_{s+\Delta}, \mathcal K_{s}; \theta), \ y_{s+\Delta}\big)$$

Each gradient step draws pairs, each with probability proportional to its weight in the loss. Several queries share a context $\mathcal K_{s}$ and reuse its final state. With several samples at step $s + \Delta$, the loss sums over each of them. A context ends at every step from the first full context on, including steps with no samples. Inside $f$, each query's offset counts from the latest sample of $\mathcal K_{s}$.

**The batch held-out loss.** The fit holds out the last $r$ steps, and scores each held-out step up to $H$ steps after $t - r$ from the context $\mathcal K_{t-r}$ that ends the held-in steps, weighted by its offset:

$$L_{i} = \frac{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta} \, \ell\big(f(\cdot \mid t-r+\Delta, x_{t-r+\Delta}, \mathcal K_{t-r}; \theta^{(i)}), \ y_{t-r+\Delta}\big)}{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta}}$$

**The online update.** $\mathrm{update}(\theta, \mathcal S)$ is one gradient step from $\theta$ on the mean of the loss below over the last $B$ samples $s$ of $\mathcal S$:

$$\ell\big(f(\cdot \mid s, x_{s}, \mathcal K_{s - \Delta_{s}}; \theta), \ y_{s}\big)$$

Each $\Delta_{s} \le H$ is drawn with probability proportional to $w_{\Delta}$, among the offsets $\mathcal S$ holds.

**Several samples, or none, at a step.** As for the Transformer learner. The context holds the latest $C$ samples whatever steps they come from, so with several samples at a step the GRU reads them in stream order. The buffer counts samples, and an online learner skips learn at a step with no new samples.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"` or `mode="online"`, around {class}`prolearn.nn.TorchGRUClassifier`. Its `fit` takes `early_stopping`, `validation_fraction`, `tol`, `n_iter_no_change` and `max_iter`, and `n_queries` is $B$. Online, its `buffer_size` is $C + H + B$. The comments `# step: batch_gru.perceive`, `# step: batch_gru.infer`, `# step: batch_gru.learn` and `# step: batch_gru.predict`, and the same four for `online_gru`, mark the steps.
