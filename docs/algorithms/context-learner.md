# Prospective Context Learners

## Algorithm: the context learner

Predicts each later step from its latest parameters and a context, the latest $C$ samples.

**Input:**

- $\left(x_{t}, y_{t}\right) \in \mathcal X \times \mathcal Y$ for $t = 1, \ldots, T$: a stream
- $f(\cdot \mid s, x, \mathcal K; \theta)$ in $\mathcal P(\mathcal Y)$, for $s \in \mathbb Z_{>0}$, $x \in \mathcal X$, $\mathcal K \in \mathcal T^{\ast}$ and $\theta \in \Theta$: a predictive distribution from a sequence model, such as a Transformer
- $C \in \mathbb Z_{>0}$: the context length
- $H \in \mathbb Z_{>0}$ and $w_{\Delta} \in [0, 1]$ for $\Delta = 1, \ldots, H$: the horizon and the offset weights
- a mode: batch or online
- $B \in \mathbb Z_{>0}$: the number of queries in an online update
- $m \in \mathbb Z_{>0}$: the buffer size. Batch: $m = t$. Online: $m = C + H + B$
- $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$: the update steps. Batch: the checkpoints $\mathcal C$. Online: every step

**Output:**

- $\theta_{t} \in \Theta$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s} \in \mathcal Y$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\theta_{t}$ and $\mathcal K_{t}$

initialize $\theta_{0} \in \Theta$, and $\mathcal D_{1:0} \gets \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: batch_transformer.perceive -->
<!-- step: batch_transformer.infer -->
<!-- step: batch_transformer.learn -->
<!-- step: batch_transformer.predict -->
<!-- step: online_transformer.perceive -->
<!-- step: online_transformer.infer -->
<!-- step: online_transformer.learn -->
<!-- step: online_transformer.predict -->

> 1. **perceive ($h$):** `# same as the learner`
>     - $\mathcal D_{t-m+1:t} \gets$ $\left(\mathcal D_{t-m+1:t-1}, \mathcal D_{t:t}\right)$, with $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$
> 2. **infer ($u$):** `# the learner has no infer step`
>     - $\mathcal K_{t} \gets$ the last $C$ samples of $\mathcal D_{t-m+1:t}$
> 3. **learn ($g$):**
>     - **if** $t \in \mathcal U$ **then**
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{update}(\theta, \mathcal D_{t-m+1:t})$ `# the learner's update, on the losses below`
>     - **else** $\theta_{t} \gets \theta_{t-1}$
> 4. **predict ($f$):** `# the learner predicts from its parameters alone`
>     - **for** $s = t + 1, t + 2, \ldots$ **do** $\hat y_{s} = \arg\max_{y}$ $f(y \mid s, x_{s}, \mathcal K_{t}; \theta_{t})$ **end for**

**end for**

With $m = t$, a batch learner fits on every sample so far, $\mathcal D_{1:t}$. Its context still moves at every step, so its predictions change between checkpoints as samples arrive.

**The update.** {doc}`The prospective learner <learner>` defines $\mathrm{update}$. Batch, it holds out the latest steps, trains on the rest until the held-out loss stops falling, then trains again from $\theta_{0}$ on every sample. Online, it is one gradient step from $\theta_{t-1}$, with no hold-out.

**The batch loss.** Each epoch takes gradient steps on the loss below, over samples $\mathcal S \in \mathcal T^{\ast}$ with last step $t^{\prime} \in \mathbb Z_{>0}$. $\mathcal S$ is the held-in samples, then every sample. It pairs each context $\mathcal K_{s}$ with each later sample up to $H$ steps ahead, as a query at that offset, weighted as the evaluation weights it. The pairs have the shape of the predict ($f$) step: a context that ends at some step, and a query some offset later.

$$\sum_{s = C}^{t^{\prime}-1} \ \sum_{\Delta = 1}^{\min(H, \, t^{\prime} - s)} w_{\Delta} \ \ell\big(f(\cdot \mid s+\Delta, x_{s+\Delta}, \mathcal K_{s}; \theta), \ y_{s+\Delta}\big)$$

Each gradient step draws pairs, each with probability proportional to its weight in the loss. Several queries share a context $\mathcal K_{s}$ and are scored in one forward pass. With several samples at step $s + \Delta$, the loss sums over each of them. A context ends at every step from the first full context on, including steps with no samples.

**The batch held-out loss.** The update holds out the last $r \in \mathbb Z_{>0}$ steps, and scores each held-out step up to $H$ steps after $t - r$ from the context $\mathcal K_{t-r}$ that ends the held-in steps. It weights each by its offset, in place of the learner's mean over the held-out samples:

$$L_{i} = \frac{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta} \, \ell^{\mathrm o}\big(f(\cdot \mid t-r+\Delta, x_{t-r+\Delta}, \mathcal K_{t-r}; \theta^{(i)}), \ y_{t-r+\Delta}\big)}{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta}}$$

**The online loss.** The one gradient step is on the mean of the loss below over the last $B$ samples $s$ of the buffer $\mathcal D_{t-m+1:t}$:

$$\ell\big(f(\cdot \mid s, x_{s}, \mathcal K_{s - \Delta_{s}}; \theta), \ y_{s}\big)$$

Each $\Delta_{s} \le H$ is drawn with probability proportional to $w_{\Delta}$, among the offsets the buffer holds. The buffer holds a fixed $C + H + B$ samples. With one sample per step, each query can take a context that ends up to $H$ steps before it. With $N \in \mathbb Z_{>0}$ samples per step, the buffer spans fewer steps, so it reaches about $H \mathbin{/} N$ steps back and longer offsets drop out.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"` or `mode="online"`, around {class}`prolearn.nn.TorchTransformerClassifier` or {class}`prolearn.nn.TorchGRUClassifier`, which share these steps. Its `fit` takes `early_stopping`, `validation_fraction`, `validation_loss`, `tol`, `n_iter_no_change` and `max_iter`, and `n_queries` is $B$. Online, its `buffer_size` is $C + H + B$. The comments `# step: batch_transformer.perceive`, `# step: batch_transformer.infer`, `# step: batch_transformer.learn` and `# step: batch_transformer.predict`, and the same four for `online_transformer`, mark the steps. Prediction, and the scoring of held-out samples in `fit`, compute each context token once per block, and each query attends to the context and to itself, so they compute only the attention the mask keeps.

(context-notation)=
## Notation

The context learner's own symbols, shared with {doc}`the GRU <gru>` and {doc}`the Transformer <transformer>`. The rest are on {doc}`the notation page <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $u : \mathcal T^{\ast} \to \mathcal T^{\ast}$ | infer: the context, the latest $C$ samples of the buffer |
| $C \in \mathbb Z_{>0}$ | context length, the number of samples a context holds |
| $\mathcal K_{r} \in \mathcal T^{\ast}$ | context at step $r$: the latest $C$ samples through $r$, each as $\left(s, x_{s}, y_{s}\right)$ with its raw step $s$ |
| $f : \mathbb Z_{>0} \times \mathcal X \times \mathcal T^{\ast} \times \Theta \to \mathcal P(\mathcal Y)$ | the context learner's predictive distribution of a query's label at step $s$ with input $x$, given a context $\mathcal K$, written $f(\cdot \mid s, x, \mathcal K; \theta)$ |
| $\mathrm{update} : \Theta \times \mathcal T^{\ast} \to \Theta$ | training from starting parameters, on samples with their raw steps |
| $\theta^{(i)} \in \Theta$, $L_{i} \in [0, \infty]$ | the parameters after iteration $i \in \mathbb Z_{\ge 0}$ of an update, and their held-out loss |
| $B \in \mathbb Z_{>0}$ | the number of queries in an online update |
| $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ | offset drawn for the online context learner's training query at step $s$ |
| $t_{0} \in \lbrace 1, \ldots, t\rbrace$ | the step of the context's oldest sample |
| $L = \vert \mathcal Y \vert \in \mathbb Z_{>0}$ | the number of labels |
| $e : \mathcal Y \to \lbrace 0, 1\rbrace^{L}$ | one-hot code of a label |
| $M \in \mathbb Z_{>0}$ | the model's width: the GRU's state size, or the Transformer's token width |
```
