# Prospective Context Agents

(the-context-learner)=
## The context agent

Labels each later sample from its latest parameters and a context, the latest $N_{\mathrm{c}}$ samples. The sample to label is the query: its step and its input, with no label yet.

**Input:**

- $\left(x_{t}, y_{t}\right) \in \mathcal X \times \mathcal Y$ for $t = 1, \ldots, T$: a stream of $T \in \mathbb Z_{>0}$ steps, with inputs in $\mathcal X \subseteq \mathbb R^{D_{x}}$ and labels in a finite set $\mathcal Y$

**Output:**

- $\theta_{t} \in \Theta$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s} \in \mathcal Y$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\theta_{t}$ and $\mathcal D_{t-N_{\mathrm{c}}+1:t}$

initialize $\theta_{0} \in \Theta$, and $\mathcal D_{1:0} \gets \emptyset$. Here $\mathcal D_{s:t}$ holds the samples of steps $s$ through $t$, from step 1 when $s < 1$

**for** $t = 1, 2, \ldots, T$, with $\mathcal D_{t-N_{\mathrm{m}}+1:t} =$ $\left(\mathcal D_{t-N_{\mathrm{m}}+1:t-1}, \left(t, x_{t}, y_{t}\right)\right)$, **do** `# the new sample joins the latest N_m`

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
>         - $\theta_{t} \gets$ $\mathrm{update}(\theta, \mathcal D_{t-N_{\mathrm{m}}+1:t})$ `# on the losses below, which perceive and think at past steps`
>     - **else** $\theta_{t} \gets \theta_{t-1}$
> 2. **perceive ($h$):** $z_{s} \gets h(\mathcal D_{t-N_{\mathrm{c}}+1:t}, s, x_{s}; \theta_{t})$ for each $s > t$ `# the context: the latest N_c samples`
> 3. **think ($g$):** call $g$, such as {ref}`the Transformer's <attention-block>` or {ref}`the GRU's <gru-think>`. $z_{s} \gets g(z_{s}, \mathcal D_{t-N_{\mathrm{c}}+1:t}; \theta_{t})$, $K_{s}$ times `# Pro-MLP and the forests skip this step`
> 4. **decide ($f$):** $\hat y_{s} = \arg\max_{y}$ $f(y \mid z_{s}; \theta_{t})$ for each $s > t$

**end for**

where:

- $N_{\mathrm{c}} \in \mathbb Z_{>0}$ is the context length, in samples
- $h : \mathcal T^{\ast} \times \mathbb Z_{>0} \times \mathcal X$ $\times \Theta \to \mathcal Z$ maps a context and a query to an internal representation in a set $\mathcal Z$. Each network's page gives its own. $\mathcal T = \mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ holds the samples with their steps, and $\mathcal T^{\ast}$ their finite sequences
- $g : \mathcal Z \times \mathcal T^{\ast} \times \Theta \to \mathcal Z$ updates that representation once, from itself and the context
- $K_{s} \in \mathbb Z_{\ge 0}$ is the # of times $g$ runs for the query at step $s$, which $g$ sets. A Transformer has one per attention block. A GRU has one per step, from the context's first to the query's. A query $s - t$ steps ahead gets $s - t$ more than the context takes
- $f : \mathcal Z \times \Theta \to \mathcal P(\mathcal Y)$ gives a predictive distribution, written $f(\cdot \mid z; \theta)$. $\mathcal P(\mathcal Y)$ is the set of distributions on $\mathcal Y$

The agent runs in one of two modes:

| | Batch | Online |
| --- | --- | --- |
| Samples kept, $N_{\mathrm{m}} \in \mathbb Z_{>0}$ | all so far, $N_{\mathrm{m}} = t$ | the latest $N_{\mathrm{m}} = N_{\mathrm{c}} + T_{\mathrm{h}} + N_{\mathrm{b}}$ |
| Update steps, $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the checkpoints, where it is evaluated | every step with a sample |
| Each update starts from | $\theta_{0}$ | $\theta_{t-1}$ |

Here $T_{\mathrm{h}} \in \mathbb Z_{>0}$ is the horizon, and $N_{\mathrm{b}} \in \mathbb Z_{>0}$ is the # of queries in an online update. The losses below weight a query $\Delta$ steps past its context by $w_{\Delta} \in [0, 1]$, for $\Delta = 1, \ldots, T_{\mathrm{h}}$.

A batch agent's context still moves at every step, so its predictions change between checkpoints as samples arrive.

**The batch loss.** Each call to $\mathrm{iterate}$ is one epoch of gradient steps on the loss below, over steps 1 to $t^{\prime}$. In the early stop step of {ref}`update <update>`, $t^{\prime} = t - T_{\mathrm{out}}$, with the last $T_{\mathrm{out}} \in \mathbb Z_{>0}$ steps held out. In its iterate step, $t^{\prime} = t$. The loss pairs each context $\mathcal D_{s-N_{\mathrm{c}}+1:s}$ with each later sample up to $T_{\mathrm{h}}$ steps ahead, as a query at that offset, weighted as the evaluation weights it. The pairs have the shape of the decide ($f$) step: a context that ends at some step, and a query some offset later. Here $p(\cdot \mid s, x, \mathcal D; \theta)$ is the distribution that perceive, think and decide give for a query $\left(s, x\right)$ and a context $\mathcal D$. The training loss is $\ell : \mathcal P(\mathcal Y) \times \mathcal Y$ $\to \mathbb R_{\ge 0}$, such as cross-entropy.

$$\sum_{s = N_{\mathrm{c}}}^{t^{\prime}-1} \ \sum_{\Delta = 1}^{\min(T_{\mathrm{h}}, \, t^{\prime} - s)} w_{\Delta} \ \ell\big(p(\cdot \mid s+\Delta, x_{s+\Delta}, \mathcal D_{s-N_{\mathrm{c}}+1:s}; \theta), \ y_{s+\Delta}\big)$$

Each gradient step draws pairs, each with probability proportional to its weight in the loss. Several queries share a context $\mathcal D_{s-N_{\mathrm{c}}+1:s}$ and are scored in one forward pass. By default the queries are drawn too, 8 per context. With `n_queries=None`, each drawn context instead scores every sample within its reach, each weighted by its share of the context's total weight. The expected gradient is the same. With several samples at step $s + \Delta$, the loss sums over each of them. A context ends at every step from the first full context on, including steps with no samples.

**The batch held-out loss.** The early stop scores each held-out step up to $T_{\mathrm{h}}$ steps after $t^{\prime} = t - T_{\mathrm{out}}$ from the context $\mathcal D_{t^{\prime}-N_{\mathrm{c}}+1:t^{\prime}}$ that ends the held-in steps. It weights each by its offset, in place of the agent's mean over the held-out samples. After iteration $i$, with parameters $\theta^{(i)} \in \Theta$ and the held-out loss $\ell^{\mathrm o} : \mathcal P(\mathcal Y) \times \mathcal Y$ $\to \mathbb R_{\ge 0}$:

$$\bar \ell_{i} = \frac{\sum_{\Delta = 1}^{\min(T_{\mathrm{h}}, T_{\mathrm{out}})} w_{\Delta} \, \ell^{\mathrm o}\big(p(\cdot \mid t^{\prime}+\Delta, x_{t^{\prime}+\Delta}, \mathcal D_{t^{\prime}-N_{\mathrm{c}}+1:t^{\prime}}; \theta^{(i)}), \ y_{t^{\prime}+\Delta}\big)}{\sum_{\Delta = 1}^{\min(T_{\mathrm{h}}, T_{\mathrm{out}})} w_{\Delta}}$$

**The online loss.** Online, the update is a single gradient step, on the mean of the loss below over the last $N_{\mathrm{b}}$ samples $s$ of the buffer $\mathcal D_{t-N_{\mathrm{m}}+1:t}$:

$$\ell\big(p(\cdot \mid s, x_{s}, \mathcal D_{s-\Delta_{s}-N_{\mathrm{c}}+1:s-\Delta_{s}}; \theta), \ y_{s}\big)$$

Each $\Delta_{s} \in \lbrace 1, \ldots, T_{\mathrm{h}}\rbrace$ is drawn with probability proportional to $w_{\Delta}$, among the offsets the buffer holds. The buffer holds a fixed $N_{\mathrm{c}} + T_{\mathrm{h}} + N_{\mathrm{b}}$ samples. With one sample per step, each query can take a context that ends up to $T_{\mathrm{h}}$ steps before it. With $N_{t} > 1$ samples at each step, the buffer spans fewer steps, so it reaches about $T_{\mathrm{h}} \mathbin{/} N_{t}$ steps back and longer offsets drop out.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the context agent, around {class}`prolearn.nn.TorchTransformerClassifier` or {class}`prolearn.nn.TorchGRUClassifier`.
