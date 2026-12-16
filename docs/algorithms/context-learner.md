# Prospective Context Agents

(the-context-learner)=
## The context agent

Labels each later sample from its latest parameters and a context, the latest $C$ samples. The sample to label is the query: its step and its input, with no label yet.

**Input:**

- $\left(x_{t}, y_{t}\right) \in \mathcal X \times \mathcal Y$ for $t = 1, \ldots, T$: a stream of $T \in \mathbb Z_{>0}$ steps, with inputs in $\mathcal X \subseteq \mathbb R^{P}$ and labels in a finite set $\mathcal Y$

**Output:**

- $\theta_{t} \in \Theta$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s} \in \mathcal Y$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\theta_{t}$ and $\mathcal D_{t-C+1:t}$

initialize $\theta_{0} \in \Theta$, and $\mathcal D_{1:0} \gets \emptyset$. Here $\mathcal D_{s:t}$ holds the samples of steps $s$ through $t$, from step 1 when $s < 1$

**for** $t = 1, 2, \ldots, T$, with $\mathcal D_{t-m+1:t} =$ $\left(\mathcal D_{t-m+1:t-1}, \left(t, x_{t}, y_{t}\right)\right)$, **do** `# the new sample joins the latest m`

<!-- step: batch_transformer.learn -->
<!-- step: batch_transformer.perceive -->
<!-- step: batch_transformer.think -->
<!-- step: batch_transformer.decide -->
<!-- step: online_transformer.learn -->
<!-- step: online_transformer.perceive -->
<!-- step: online_transformer.think -->
<!-- step: online_transformer.decide -->

> 1. **learn ($u$):** call {ref}`update <update>`
>     - **if** $t \in \mathcal U$ **then**
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{update}(\theta, \mathcal D_{t-m+1:t})$ `# on the losses below, which perceive and think at past steps`
>     - **else** $\theta_{t} \gets \theta_{t-1}$
> 2. **perceive ($h$):** $z_{s} \gets h(\mathcal D_{t-C+1:t}, s, x_{s}; \theta_{t})$ for each $s > t$ `# the context: the latest C samples`
> 3. **think ($g$):** $z_{s} \gets g(z_{s}, \mathcal D_{t-C+1:t}; \theta_{t})$, $K_{s}$ times `# Pro-MLP and the forests skip this step`
> 4. **decide ($f$):** $\hat y_{s} = \arg\max_{y}$ $f(y \mid z_{s}; \theta_{t})$ for each $s > t$

**end for**

where:

- $C \in \mathbb Z_{>0}$ is the context length, in samples
- $h : \mathcal T^{\ast} \times \mathbb Z_{>0} \times \mathcal X$ $\times \Theta \to \mathcal Z$ maps a context and a query to an internal representation in a set $\mathcal Z$. Each network's page gives its own. $\mathcal T = \mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ holds the samples with their steps, and $\mathcal T^{\ast}$ their finite sequences
- $g : \mathcal Z \times \mathcal T^{\ast} \times \Theta \to \mathcal Z$ updates that representation once, from itself and the context
- $K_{s} \in \mathbb Z_{\ge 0}$ is the # of times $g$ runs for the query at step $s$, which $g$ sets. A Transformer has one per attention block. A GRU has one per step, from the context's first to the query's, so a later query gets more
- $f : \mathcal Z \times \Theta \to \mathcal P(\mathcal Y)$ gives a predictive distribution, written $f(\cdot \mid z; \theta)$. $\mathcal P(\mathcal Y)$ is the set of distributions on $\mathcal Y$

The agent runs in one of two modes:

| | Batch | Online |
| --- | --- | --- |
| Samples kept, $m \in \mathbb Z_{>0}$ | all so far, $m = t$ | the latest $m = C + H + B$ |
| Update steps, $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the checkpoints, where it is evaluated | every step with a sample |
| Each update starts from | $\theta_{0}$ | $\theta_{t-1}$ |

Here $H \in \mathbb Z_{>0}$ is the horizon, and $B \in \mathbb Z_{>0}$ is the # of queries in an online update. The losses below weight a query $\Delta$ steps past its context by $w_{\Delta} \in [0, 1]$, for $\Delta = 1, \ldots, H$.

A batch agent's context still moves at every step, so its predictions change between checkpoints as samples arrive.

**The batch loss.** Each call to $\mathrm{iterate}$ is one epoch of gradient steps on the loss below, over steps 1 to $t^{\prime}$. In the early stop step of {ref}`update <update>`, $t^{\prime} = t - r$, with the last $r \in \mathbb Z_{>0}$ steps held out. In its iterate step, $t^{\prime} = t$. The loss pairs each context $\mathcal D_{s-C+1:s}$ with each later sample up to $H$ steps ahead, as a query at that offset, weighted as the evaluation weights it. The pairs have the shape of the decide ($f$) step: a context that ends at some step, and a query some offset later. Here $p(\cdot \mid s, x, \mathcal D; \theta)$ is the distribution that perceive, think and decide give for a query $\left(s, x\right)$ and a context $\mathcal D$. The training loss is $\ell : \mathcal P(\mathcal Y) \times \mathcal Y$ $\to \mathbb R_{\ge 0}$, such as cross-entropy.

$$\sum_{s = C}^{t^{\prime}-1} \ \sum_{\Delta = 1}^{\min(H, \, t^{\prime} - s)} w_{\Delta} \ \ell\big(p(\cdot \mid s+\Delta, x_{s+\Delta}, \mathcal D_{s-C+1:s}; \theta), \ y_{s+\Delta}\big)$$

Each gradient step draws pairs, each with probability proportional to its weight in the loss. Several queries share a context $\mathcal D_{s-C+1:s}$ and are scored in one forward pass. With several samples at step $s + \Delta$, the loss sums over each of them. A context ends at every step from the first full context on, including steps with no samples.

**The batch held-out loss.** The early stop scores each held-out step up to $H$ steps after $t - r$ from the context $\mathcal D_{t-r-C+1:t-r}$ that ends the held-in steps. It weights each by its offset, in place of the agent's mean over the held-out samples. After iteration $i$, with parameters $\theta^{(i)} \in \Theta$ and the held-out loss $\ell^{\mathrm o} : \mathcal P(\mathcal Y) \times \mathcal Y$ $\to \mathbb R_{\ge 0}$:

$$L_{i} = \frac{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta} \, \ell^{\mathrm o}\big(p(\cdot \mid t-r+\Delta, x_{t-r+\Delta}, \mathcal D_{t-r-C+1:t-r}; \theta^{(i)}), \ y_{t-r+\Delta}\big)}{\sum_{\Delta = 1}^{\min(H, r)} w_{\Delta}}$$

**The online loss.** Online, the update is a single gradient step, on the mean of the loss below over the last $B$ samples $s$ of the buffer $\mathcal D_{t-m+1:t}$:

$$\ell\big(p(\cdot \mid s, x_{s}, \mathcal D_{s-\Delta_{s}-C+1:s-\Delta_{s}}; \theta), \ y_{s}\big)$$

Each $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ is drawn with probability proportional to $w_{\Delta}$, among the offsets the buffer holds. The buffer holds a fixed $C + H + B$ samples. With one sample per step, each query can take a context that ends up to $H$ steps before it. With $N \in \mathbb Z_{>0}$ samples per step, the buffer spans fewer steps, so it reaches about $H \mathbin{/} N$ steps back and longer offsets drop out.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the context agent, around {class}`prolearn.nn.TorchTransformerClassifier` or {class}`prolearn.nn.TorchGRUClassifier`.
