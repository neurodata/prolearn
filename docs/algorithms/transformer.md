# Prospective Context Learners

A context learner runs the cycle of {doc}`the prospective learner <learner>`, perceive ($h$), learn ($g$) and predict ($f$), and adds one step, infer ($u$), which keeps the latest $C$ samples as a context. Its predictive distribution reads that context, so any model of a sequence can supply it. Each step's comment says how it differs from the same step of the prospective learner. Its notation is in the context learners section of {doc}`the notation <notation>`.

The experiments fill $f$ with a Transformer or a GRU. In the Transformer, each context sample is one token, and the query is one more token whose label is replaced by a learned embedding. Three arms differ only in how time enters $f$:

- **TF:** no time. Rotary attention sees each token's place in the context.
- **RoPE-TF:** rotary attention sees each token's step, so the query sees its offset to every context sample.
- **Pro-TF:** each token carries the time features $\phi_{t}(s)$ of its step, as in the MLP. Rotary attention sees places, as in TF.

Each runs in batch and online modes. OTF, RoPE-OTF and Pro-OTF are the online versions.

In the GRU, a recurrent network reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input. It trains as the Transformer does. {ref}`Its predictive distribution <step-gru>` is below.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each of the $H$ offsets, in place of the ticks. Figures label it GRU (offset table).

The switching experiments run the GRU and RoPE-TF at about Pro-MLP's size, labeled GRU and TF. That TF's rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features, set by `rope_base="harmonic"` and `rope_stride=3`. There, the Transformer whose queries take the next place is labeled TF (large, no query place).

## Algorithm: the context learner

Keeps the samples of its latest $m$ steps, each with its raw step, updates its parameters on them at its update steps, and predicts every later step from the latest parameters and the latest context. It runs in one of two modes. A *batch* learner keeps every sample and trains from scratch at each checkpoint. An *online* learner keeps its latest $m$ steps and takes one update from its last parameters at every step.

**Input:**

- $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$: a stream
- $f(\cdot \mid s, x, \mathcal K; \theta)$: a predictive distribution from a sequence model, such as a Transformer
- $\phi$: time features, for Pro-TF. Some fit a window to the steps seen, such as polynomial features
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
>         - $\phi_{t} \gets$ $\phi$ fit to the steps seen, $1, \ldots, t$ `# fixed features ignore them`
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{fit}(\theta, \mathcal D_{t-m+1:t})$ `# the learner's fit, with the update and held-out loss below, each token of step s carrying phi_t(s). Batch: prospective rule. Online: no hold-out and one iteration, so one update`
>     - **else** $\phi_{t} \gets \phi_{t-1}$ and $\theta_{t} \gets \theta_{t-1}$
> 4. **predict ($f$):** `# the learner predicts from its parameters alone`
>     - **for** $s = t + 1, t + 2, \ldots$ **do** $\hat y_{s} = \arg\max_{y}$ $f(y \mid s, x_{s}, \mathcal K_{t}; \theta_{t})$, each token of step $s^{\prime}$ carrying $\phi_{t}(s^{\prime})$ **end for**

**end for**

With $m = t$, a batch learner fits on every sample so far, $\mathcal D_{1:t}$. Its context still moves at every step, so its predictions change between checkpoints as samples arrive. Its time features stay $\phi_{t}$ of the last checkpoint until the next one.

Online, the time features are fit to every step seen, though the buffer keeps only the latest $m$ samples, as in {doc}`the prospective learner <learner>`. Each update recomputes the features of the buffer's tokens under $\phi_{t}$.

**The batch update.** $\mathrm{update}(\theta, \mathcal S)$ is one epoch of gradient steps from $\theta$ on the loss below, with $t^{\prime}$ the last step of $\mathcal S$. It pairs each context $\mathcal K_{s}$ with each later sample up to $H$ steps ahead, as a query at that offset, weighted as the evaluation weights it. The pairs have the shape of the predict ($f$) step: a context that ends at some step, and a query some offset later.

$$\sum_{s = C}^{t^{\prime}-1} \ \sum_{\Delta = 1}^{\min(H, \, t^{\prime} - s)} w_{\Delta} \ \ell\big(f(\cdot \mid s+\Delta, x_{s+\Delta}, \mathcal K_{s}; \theta), \ y_{s+\Delta}\big)$$

Each gradient step draws pairs, each with probability proportional to its weight in the loss. Several queries share a context $\mathcal K_{s}$ and are scored in one forward pass. With several samples at step $s + \Delta$, the loss sums over each of them. A context ends at every step from the first full context on, including steps with no samples.

**The batch held-out loss.** The fit holds out the last $r$ steps, and scores each held-out step up to $H$ steps after $t - r$ from the context $\mathcal K_{t-r}$ that ends the held-in steps. It weights each by its offset, in place of the learner's mean over the held-out samples:

$$L_{i} = \frac{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta} \, \ell^{\mathrm o}\big(f(\cdot \mid t-r+\Delta, x_{t-r+\Delta}, \mathcal K_{t-r}; \theta^{(i)}), \ y_{t-r+\Delta}\big)}{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta}}$$

**The online update.** $\mathrm{update}(\theta, \mathcal S)$ is one gradient step from $\theta$ on the mean of the loss below over the last $B$ samples $s$ of $\mathcal S$:

$$\ell\big(f(\cdot \mid s, x_{s}, \mathcal K_{s - \Delta_{s}}; \theta), \ y_{s}\big)$$

Each $\Delta_{s} \le H$ is drawn with probability proportional to $w_{\Delta}$, among the offsets $\mathcal S$ holds. The buffer holds a fixed $C + H + B$ samples. With one sample per step, each query can take a context that ends up to $H$ steps before it. With $k$ samples per step, the buffer spans fewer steps, so it reaches about $H \mathbin{/} k$ steps back and longer offsets drop out.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"` or `mode="online"`, around {class}`prolearn.nn.TorchTransformerClassifier` or {class}`prolearn.nn.TorchGRUClassifier`, which share these steps. Its `fit` takes `early_stopping`, `validation_fraction`, `validation_loss`, `tol`, `n_iter_no_change` and `max_iter`, and `n_queries` is $B$. Online, its `buffer_size` is $C + H + B$. The comments `# step: batch_transformer.perceive`, `# step: batch_transformer.infer`, `# step: batch_transformer.learn` and `# step: batch_transformer.predict`, and the same four for `online_transformer`, mark the steps. Prediction, and the scoring of held-out samples in `fit`, compute each context token once per block, and each query attends to the context and to itself, so they compute only the attention the mask keeps.

(step-gru)=
## Algorithm: the GRU's predictive distribution

The GRU reaches each query by ticking on through the steps up to the query's step. It fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as above, with the same losses. It assumes one sample per step.

**Input:**

- $s$ and $x$: a query's step and input, with $s > t$
- $\mathcal K_{t}$: a context, the latest $C$ samples through step $t$, the oldest at step $t_{0}$
- $\theta = (\theta^{c}, \theta^{h})$: the cell's and the head's parameters

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

<!-- step: stepwise_gru.embed -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

1. **embed:** $v_{r} = (x_{r}, e(y_{r}), 0)$ for $r = t_{0}, \ldots, t$
2. **recur:** $z_{r} = \gamma(z_{r-1}, v_{r}; \theta^{c})$ for $r = t_{0}, \ldots, t$, from $z_{t_{0}-1} = 0$
3. **roll forward:** $z_{r} = \gamma(z_{r-1}, v^{\varnothing}; \theta^{c})$ for $r = t + 1, \ldots, s$
4. **read out:** $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $\eta(z_{s}, x; \theta^{h})$

A query at offset $\Delta$ reads $z_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.

**Code.** {class}`prolearn.nn.TorchGRUClassifier` with `rollout=True`. The comments `# step: stepwise_gru.embed`, `# step: stepwise_gru.recur`, `# step: stepwise_gru.roll` and `# step: stepwise_gru.read` mark the steps.

(rope-tf)=
## Algorithm: TF's predictive distribution

TF reaches each query by attention that sees only offsets. It fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as above, with the same losses. It assumes one sample per step.

**Input:**

- $s$ and $x$: a query's step and input, with $s > t$
- $\mathcal K_{t}$: a context, the latest $C$ samples through step $t$, the oldest at step $t_{0}$
- $\theta = (\theta^{a}, \theta^{b}, \theta^{h})$: the embedding's, the block's and the head's parameters

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

1. **embed:** $a_{r} = \alpha(x_{r}, e(y_{r}); \theta^{a})$ for $r = t_{0}, \ldots, t$, and $a_{s} = \alpha(x, m; \theta^{a})$
2. **attend:** $q = \beta(a_{s}, \mathcal A_{s}; \theta^{b})$
3. **read out:** $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $\eta(q; \theta^{h})$

The block $\beta$ is one Transformer block: attention from the query's token to the context tokens and to itself, then a feedforward layer, with residuals. Attention rotates pair $k$ of each query and key by the angle $\omega_{k} \Delta$, for a token at offset $\Delta$ from the query, so it sees only offsets. The angles follow the harmonic ladder $\omega_{k} = \pi / (1 + 3k)$, for $k = 0, \ldots, 7$, with periods of 2 to 44 steps. With one block, the query reads the context tokens themselves, and nothing encodes the context first.

**Code.** {class}`prolearn.nn.TorchTransformerClassifier` with `rope_base="harmonic"` and `rope_stride=3`.
