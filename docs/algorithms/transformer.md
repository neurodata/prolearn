# Transformer prospective learner

The learner predicts each later step's label from a context of its latest samples. Its notation is in the Transformer section of {doc}`the notation <index>`.

The Transformer runs the same cycle as the {doc}`batch <batch>` and {doc}`online <online>` prospective learners: perceive ($h$), learn ($g$), predict ($f$). It adds one step, infer ($u$), which keeps the latest $C$ samples as a context. Its predictive distribution reads that context. Each step's comment says how it differs from the same step of the batch prospective learner, for the batch Transformer, or of the online prospective learner, for the online one.

The pseudocode is written for one sample per step.

The model inside $f$ is a Transformer. Each context sample is one token, and the query is one more token whose label is replaced by a learned embedding. Rotary attention sees each step $s$ as a timestamp, so the query sees its offset to every context sample. Two arms differ only in how time enters $f$: no time, with tokens in order alone, and rotary attention on the steps.

## Batch Transformer

**Input:** a stream $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$; a predictive distribution $f(\cdot \mid s, x, \mathcal K; \theta)$; a context length $C$; a horizon $H$ and weights $w_{\Delta}$; checkpoints $\mathcal C$

**Output:** parameters $\theta_{t}$ at each checkpoint, and predictions $\hat y_{t+\Delta}$

initialize $\mathcal D_{1:0} \leftarrow \emptyset$

<!-- step: batch_transformer.perceive -->
<!-- step: batch_transformer.infer -->
<!-- step: batch_transformer.learn -->
<!-- step: batch_transformer.predict -->

1. **for** $t = 1, 2, \ldots, T$ **do**
    1. **perceive ($h$):** $\mathcal D_{1:t}$ becomes $\mathcal D_{1:t-1} \cup \mathcal D_{t:t}$, each sample kept with its raw step $t$ `# the batch prospective learner keeps the time features of t, not t itself`
    2. **infer ($u$):** $\mathcal K_{t} \leftarrow$ the latest $C$ samples of $\mathcal D_{1:t}$ `# the batch prospective learner has no infer step: it carries nothing from the data to predict except its parameters`
    3. **learn ($g$):** **if** $t \in \mathcal C$ **then** $\theta_{t} \leftarrow \arg\min_{\theta} L_{t}(\theta)$ from new weights, **else** $\theta_{t} \leftarrow \theta_{t-1}$ `# the batch prospective learner trains each sample to predict its own label from its own input and time. Here each sample is a query, predicted from a context of C samples that ends some steps before it`
    4. **predict ($f$):** for each later step $t + \Delta$, when $x_{t+\Delta}$ arrives, $\hat y_{t+\Delta}$ is the most probable label under $f$ for the query $\left(t+\Delta, x_{t+\Delta}\right)$, given $\mathcal K_{t}$ and $\theta_{t}$ `# the batch prospective learner predicts from its parameters alone. Here the prediction also reads the latest C samples, so it can change between refits as new samples arrive`
2. **end for**

The loss pairs each past context $\mathcal K_{r}$ with each later sample up to $H$ steps ahead, as a query at that offset, weighted as the evaluation weights it:

$$L_{t}(\theta) = \sum_{r = C}^{t-1} \ \sum_{\Delta = 1}^{\min(H, \, t - r)} w_{\Delta} \ \ell\big(f(\cdot \mid r+\Delta, x_{r+\Delta}, \mathcal K_{r}; \theta), \ y_{r+\Delta}\big)$$

The training pairs have the same shape as the predict ($f$) step: a context that ends at some step, and a query some offset later.

$\arg\min$ is approximate: gradient steps from new weights, with prospective early stopping as in the batch prospective learner. Each gradient step draws a context $\mathcal K_{r}$ and several queries after it, scored in one forward pass. That changes the cost of a step, not $L_{t}$.

**Several samples, or none, at a step.** $\mathcal K_{t}$ holds the latest $C$ samples, whatever steps they come from. $L_{t}$ sums over every sample at step $r + \Delta$.

## Online Transformer

**Input:** a stream $\left(x_{t}, y_{t}\right)$ for $t = 1, \ldots, T$; a predictive distribution $f(\cdot \mid s, x, \mathcal K; \theta)$; a context length $C$; a horizon $H$ and weights $w_{\Delta}$; a buffer size $m$

**Output:** parameters $\theta_{t}$ at every $t$, and predictions $\hat y_{t+\Delta}$

initialize $\theta_{0}$, and $\mathcal M_{0} \leftarrow \emptyset$

<!-- step: online_transformer.perceive -->
<!-- step: online_transformer.infer -->
<!-- step: online_transformer.learn -->
<!-- step: online_transformer.predict -->

1. **for** $t = 1, 2, \ldots, T$ **do**
    1. **perceive ($h$):** $\mathcal M_{t} \leftarrow$ the latest $C + H + m$ samples of $\mathcal M_{t-1} \cup \mathcal D_{t:t}$ `# the online prospective learner keeps the latest m samples. Here each of those m also needs a context that ends up to H steps before it`
    2. **infer ($u$):** $\mathcal K_{t} \leftarrow$ the latest $C$ samples of $\mathcal M_{t}$ `# the online prospective learner has no infer step: it carries nothing from the data to predict except its parameters`
    3. **learn ($g$):** one gradient step on the mean over the latest $m$ samples $s$ of the loss $\ell$ of $f(\cdot \mid s, x_{s}, \mathcal K_{s - \Delta_{s}}; \theta)$ against $y_{s}$, from $\theta_{t-1}$, with each $\Delta_{s} \le H$ drawn with probability $w_{\Delta}$ `# the online prospective learner trains each buffered sample to predict its own label from its own input and time. Here each is a query, predicted from a context that ends a drawn offset before it`
    4. **predict ($f$):** for each later step $t + \Delta$, when $x_{t+\Delta}$ arrives, $\hat y_{t+\Delta}$ is the most probable label under $f$ for the query $\left(t+\Delta, x_{t+\Delta}\right)$, given $\mathcal K_{t}$ and $\theta_{t}$ `# the online prospective learner predicts from its parameters alone. Here the prediction also reads the latest C samples`
2. **end for**

The buffer holds $C + H + m$ samples so that each of the latest $m$ samples can take a context that ends up to $H$ steps before it. An offset is drawn only among those the buffer holds, with the weights renormalized over them.

**Several samples, or none, at a step.** As for the online prospective learner: the buffer counts samples, and a step with no new samples still takes one update on those held.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop with `mode="batch"` or `mode="online"`, around {class}`prolearn.nn.TorchTransformerClassifier`. Online, its `buffer_size` is $C + H + m$. The comments `# step: batch_transformer.perceive`, `# step: batch_transformer.infer`, `# step: batch_transformer.learn` and `# step: batch_transformer.predict`, and the same four for `online_transformer`, mark the steps.
