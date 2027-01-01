# Prospective Agents

(arch-mlp)=
## Architecture: Pro-MLP and MLP

The network runs two steps of {ref}`the agent <the-learner>`, each bracketed in green. Perceive ($h$) maps a query, its input and its step, through two hidden layers to the internal representation, $z^{(2)}$. Decide ($f$) turns it into a distribution over labels. Both hidden layers see only one query, and think is what carries a representation across samples or steps. So Pro-MLP and MLP do not think. Learn ($u$) sets the parameters $\theta$.

```{image} architectures/mlp.svg
:alt: Pro-MLP, a two-layer ReLU network on x and 50 harmonic features of the step
:class: schematic
```

*Pro-MLP is a two-layer ReLU network on $x_{s}$ and the 50 Fourier features $\phi(s)$ of its step $s$. MLP drops $\phi(s)$ and keeps 1,186 of the 2,786 weights. {class}`prolearn.nn.TorchMLPClassifier` builds it.*

For a query with input $x_{s}$ at step $s$, the network computes:

$$
\begin{array}{rcll}
z^{(0)} & = & (\mathrm{std}(x_{s}), \phi(s)) & \in \mathbb R^{D_{x} + D_{\phi}} \\
z^{(l)} & = & \mathrm{ReLU}(W_{l} z^{(l-1)} + c_{l}) & \in \mathbb R^{D_{z}}, \quad l = 1, \ldots, L \\
f(\cdot \mid z^{(L)}; \theta) & = & \mathrm{softmax}(W_{L+1} z^{(L)} + c_{L+1}) & \in [0, 1]^{D_{y}}
\end{array}
$$

where $D_{x}$ is the # of inputs per sample (here 1), $D_{\phi}$ is the # of time features (here 50), $D_{z}$ is the # of hidden units per layer (here 32), $L$ is the # of hidden layers (here 2), and $D_{y}$ is the # of labels (here 2).

Here $\mathrm{std}$ standardizes each input by its mean and standard deviation over the training samples, and $\phi$ gives the Fourier features. The parameters $\theta$ are the weights $W$ and biases $c$.

The schematic draws $L = 2$ hidden layers. Each box holds the right-hand side of one equation, and the arrow out of it carries the left-hand side. The last box computes $f$ and takes the label with the highest probability, $\hat y_{s}$.

(the-learner)=
## The agent

**Input:**

- $\left(x_{t}, y_{t}\right) \in \mathcal X \times \mathcal Y$ for $t = 1, \ldots, T$: a stream of $T \in \mathbb Z_{>0}$ steps, with inputs in $\mathcal X \subseteq \mathbb R^{D_{x}}$ and labels in a finite set $\mathcal Y$

**Output:**

- $\theta_{t} \in \Theta$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s} \in \mathcal Y$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\phi_{t}$ and $\theta_{t}$

initialize $\theta_{0} \in \Theta$, and $\mathcal D_{1:0} \gets \emptyset$. Here $\mathcal D_{s:t}$ holds the samples of steps $s$ through $t$, from step 1 when $s < 1$. A step may hold several samples, or none, and $\left(t, x_{t}, y_{t}\right)$ stands for all of step $t$'s samples

**for** $t = 1, 2, \ldots, T$, with $\mathcal D_{t-N_{\mathrm{m}}+1:t} =$ $\left(\mathcal D_{t-N_{\mathrm{m}}+1:t-1}, \left(t, x_{t}, y_{t}\right)\right)$, **do** `# the new step joins the latest N_m steps. SL: without t`

<!-- step: batch.perceive -->
<!-- step: batch.learn -->
<!-- step: batch.decide -->
<!-- step: online.perceive -->
<!-- step: online.learn -->
<!-- step: online.decide -->

> 1. **learn ($u$):** call {ref}`update <update>` `# SL: same update, with x alone`
>     - **if** $t \in \mathcal U$ **then**
>         - Fourier: $\phi_{t} \gets \phi$. Monomial: $\phi_{t}(s) \gets \left(\tilde s, \ldots, \tilde s^{D_{\phi}}\right)$, with $\tilde s = 2 (s - 1) / (t + T_{\mathrm{h}} - 1) - 1$ `# T_h: the horizon. Scales steps 1 to t + T_h onto -1 to 1`
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{update}(\theta, \mathcal D_{t-N_{\mathrm{m}}+1:t})$ `# perceives each past step`
>     - **else** $\phi_{t} \gets \phi_{t-1}$ and $\theta_{t} \gets \theta_{t-1}$
> 2. **perceive ($h$):** $z_{s} \gets h(\phi_{t}(s), x_{s}; \theta_{t})$ for each $s > t$ `# SL: x alone`
> 3. **decide ($f$):** call $f$, such as {ref}`Pro-MLP <arch-mlp>`
>     - **for** $s = t + 1, t + 2, \ldots$ **do**  $\hat y_{s} = \arg\max_{y}$ $f(y \mid z_{s}; \theta_{t})$ **end for**

**end for**

where:

- $\phi : \mathbb Z_{>0} \to \Phi$ gives the time features, with values in $\Phi \subset \mathbb R^{D_{\phi}}$, such as the Fourier and monomial features of {doc}`the algorithms page <index>`
- $h : \Phi \times \mathcal X \times \Theta \to \mathcal Z$ maps the time features and the input to an internal representation in a set $\mathcal Z$. For an MLP it is the hidden layers. For the trees it returns its inputs
- $f : \mathcal Z \times \Theta \to \mathcal P(\mathcal Y)$ gives a predictive distribution, written $f(\cdot \mid z; \theta)$, for example from an MLP's last layer, gradient-boosted trees or an adaptive random forest (ARF). $\mathcal P(\mathcal Y)$ is the set of distributions on $\mathcal Y$

The agent runs in one of two modes:

| | Batch | Online |
| --- | --- | --- |
| Steps whose samples are kept, $N_{\mathrm{m}} \in \mathbb Z_{>0}$ | all so far, $N_{\mathrm{m}} = t$ | the latest $N_{\mathrm{m}}$ |
| Update steps, $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the checkpoints, where it is evaluated | every step with a sample |
| Each update starts from | $\theta_{0}$ | $\theta_{t-1}$ |

Pro-MLP, Pro-Forest and Pro-OForest label each query from its own input and step alone. No step carries $z_{s}$ across samples, so they do not {doc}`think <index>`.

(update)=
## Subroutine: $\mathrm{update}$

The learn ($u$) step of both agents calls it.

**Input:**

- $\theta^{(0)} \in \Theta$: starting parameters
- $\mathcal D_{1:N}$, in $\left(\mathbb Z_{>0} \times \mathcal X \times \mathcal Y\right)^{\ast}$: the samples of $N \in \mathbb Z_{>0}$ steps, each with its step $s$. Only steps with samples count, numbered here from 1 in order

**Output:**

- $\theta \in \Theta$: parameters

<!-- step: batch.hold_out -->
<!-- step: batch.choose_epochs -->
<!-- step: batch.choose_iterations -->
<!-- step: batch.iterate -->
<!-- step: batch.keep_best -->
<!-- step: online.hold_out -->
<!-- step: online.choose_steps -->
<!-- step: online.iterate -->

> 1. **hold out:** $N_{\mathrm{out}} \gets \lceil v N \rceil$ `# whole steps. SL: draws the N_out steps uniformly without replacement`
>     - $\mathcal D_{\mathrm{in}} \gets \mathcal D_{1:N-N_{\mathrm{out}}}$ and $\mathcal D_{\mathrm{out}} \gets \mathcal D_{N-N_{\mathrm{out}}+1:N}$
>     - **if** $N_{\mathrm{out}} = N$ **then return** $\mathrm{iterate}(\theta^{(0)}, \mathcal D_{1:N})$ `# no step is left to train on, as at N = 1. Batch: up to I iterations`
> 2. **early stop:** `# SL: keep every iteration through the stop`
>     - **for** $i = 0, 1, \ldots, I$ **do**
>         - **if** $i \ge 1$ **then** $\theta^{(i)} \gets$ $\mathrm{iterate}(\theta^{(i-1)}, \mathcal D_{\mathrm{in}})$ `# an MLP: one epoch. Boosted trees: one more tree`
>         - $\bar \ell_{i} \gets \frac{1}{N_{\mathrm{out}}} \sum_{(s, x, y) \in \mathcal D_{\mathrm{out}}}$ $\frac{1}{n_{s}} \ell^{\mathrm o}(p(\cdot \mid s, x; \theta^{(i)}), y)$ `# the held-out loss, each step weighted equally. Batch: infinite at i = 0`
>         - **if** $i < I_{0}$ **then** $m_{i} \gets \infty$, and go on to the next $i$ `# too early to choose or to count against patience`
>         - $m_{i} \gets \min_{I_{0} \le i' \le i} \bar \ell_{i'}$
>         - **if** $i \ge I_{0} + I_{\mathrm p}$ and $\bar \ell_{i'} > m_{i'-1} - \delta$ for each $i' = i - I_{\mathrm p} + 1, \ldots, i$ **then break**
>     - **end for**, with $\bar I$ the last $i$ the loop ran
>     - $i^{\ast} \gets \arg\min_{I_{0} \le i \le \bar I} \bar \ell_{i}$, the smallest on ties
> 3. **iterate:** $\theta \gets \theta^{(0)}$ `# SL: keeps the best iteration, trained without the held-out samples`
>     - **for** $i = 1, \ldots, i^{\ast}$ **do** $\theta \gets \mathrm{iterate}(\theta, \mathcal D_{1:N})$ **end for**

where:

- $v \in (0, 1)$ is the held-out share of the steps
- $n_{s} \in \mathbb Z_{>0}$ is the # of samples at step $s$
- $I \in \mathbb Z_{>0}$ is the most iterations, and $I_{0} \in \lbrace 0, \ldots, I\rbrace$ the fewest the search may choose
- $\mathrm{iterate} : \Theta \times \left(\mathbb Z_{>0} \times \mathcal X \times \mathcal Y\right)^{\ast}$ $\to \Theta$ is one iteration of training on samples, starting at given parameters
- $\ell^{\mathrm o} : \mathcal P(\mathcal Y) \times \mathcal Y$ $\to \mathbb R_{\ge 0}$ is the held-out loss, the 0-1 loss by default, or the cross-entropy
- $p(\cdot \mid s, x; \theta)$ is the distribution that perceive and decide give at step $s$, $f(\cdot \mid h(\phi_{t}(s), x; \theta); \theta)$. For {ref}`the context agent <the-context-learner>` it also reads a context, as that page's losses show
- $I_{\mathrm p} \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$ is the patience. $I_{\mathrm p} = \infty$ searches all $I$ iterations
- $\delta \in [0, \infty)$ is the tolerance

(training-loss)=
**The training loss.** For Pro-MLP, each call to $\mathrm{iterate}$ is one epoch of gradient steps on the loss of $\theta$ over the samples it is given, $\mathcal D$. The loss is cumulative, with one term for every sample so far in batch mode:

$$\sum_{(s, x, y) \in \mathcal D} \ell\big(p(\cdot \mid s, x; \theta), \ y\big)$$

Here $\ell : \mathcal P(\mathcal Y) \times \mathcal Y$ $\to \mathbb R_{\ge 0}$ is the training loss, the cross-entropy. An epoch visits each sample once, in random order, and weights each equally.

One sum is enough because the prediction for step $s$ depends on $s$ and $x$ alone, not on the step it is made from. {ref}`The context agent's <the-context-learner>` prediction also depends on its context, so its loss sums over pairs of a context and a later sample. If that sum ran over every past step $r < s$ with $s - r \le T_{\mathrm{h}}$, with equal weights, an agent without context would count the sample of step $s$ a total of $\min(s - 1, T_{\mathrm{h}})$ times. Pro-MLP counts it once, so the first $T_{\mathrm{h}}$ steps weigh relatively more than in that sum.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the agent. Its models are {class}`prolearn.nn.TorchMLPClassifier`, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, {class}`prolearn.baselines.YDFObliqueClassifier` and {class}`prolearn.baselines.ARFClassifier`.

(regression)=
## Regression

A regression agent predicts a real number, $\mathcal Y = \mathbb R$. It is the batch agent above with its `update`, and three steps change. Write $\hat y(s, x; \theta) = f(h(\phi_{t}(s), x; \theta); \theta)$ for the prediction at step $s$.

<!-- step: regression.learn -->
<!-- step: regression.early_stop -->
<!-- step: regression.decide -->

> - **learn ($u$):** each call to $\mathrm{iterate}$ is one epoch of gradient steps on $\sum_{(s, x, y) \in \mathcal D} \left(\hat y(s, x; \theta) - y\right)^{2}$ `# the squared error replaces the cross-entropy`
> - **early stop:** the held-out loss of a sample is $\left(\hat y(s, x; \theta^{(i)}) - y\right)^{2}$ `# replaces the 0-1 loss`
> - **decide ($f$):** **for** $s = t + 1, t + 2, \ldots$ **do** $\hat y_{s} \gets f(z_{s}; \theta_{t})$ **end for** `# no arg max`

where $f : \mathcal Z \times \Theta \to \mathbb R$ returns a number, not a distribution. For an MLP it is a linear last layer, $f(z^{(L)}; \theta) = W_{L+1} z^{(L)} + c_{L+1}$, with one output and no softmax. Each gradient step takes one minibatch, and its loss is the sum over the minibatch divided by the size of a full one. So a short last minibatch takes a smaller step, and every sample counts the same. The squared error is least at the conditional mean, so $f$ estimates $\mathbb E[y_{s} \mid s, x_{s}]$.

The agent does not scale its targets, so a stream should give them a variance near 1. {ref}`The evals page <evals-regression>` scores it by the prospective squared error.

**Code.** {class}`prolearn.prospective.ProspectiveRegressor` adds the time features, and {class}`prolearn.nn.TorchMLPRegressor` is the MLP.
