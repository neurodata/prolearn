# Prospective Learners

## Algorithm: the learner

Keeps the samples of its latest $m$ steps, updates its parameters on them at its update steps, and predicts every later step from the latest parameters. It runs in one of two modes. A *batch* learner keeps every sample and trains from scratch at each checkpoint. An *online* learner keeps its latest $m$ steps and updates from its last parameters at every step.

**Input:**

- $\left(x_{t}, y_{t}\right) \in \mathcal X \times \mathcal Y$ for $t = 1, \ldots, T$: a stream
- $f$, from $\Phi \times \mathcal X \times \Theta$ to $\mathcal P(\mathcal Y)$: a predictive distribution, written $f(\cdot \mid \phi(t), x; \theta)$, for example from an MLP, gradient-boosted trees or an adaptive random forest (ARF)
- $\phi : \mathbb Z_{>0} \to \Phi$: time features. Some fit a window to the steps seen, such as polynomial features
- a mode: batch or online
- $m \in \mathbb Z_{>0}$: the buffer size. Batch: $m = t$
- $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$: the update steps. Batch: the checkpoints $\mathcal C$. Online: every step

**Output:**

- $\theta_{t} \in \Theta$ for each $t = 1, \ldots, T$: parameters
- $\hat y_{s} \in \mathcal Y$ for each $t = 1, \ldots, T$ and each $s > t$: predictions from $\phi_{t}$ and $\theta_{t}$

initialize $\theta_{0} \in \Theta$, and $\mathcal D_{1:0} \gets \emptyset$

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: batch.perceive -->
<!-- step: batch.learn -->
<!-- step: batch.predict -->
<!-- step: online.perceive -->
<!-- step: online.learn -->
<!-- step: online.predict -->

> 1. **perceive ($h$):** `# SL: store (x_t, y_t), without t`
>     - $\mathcal D_{t-m+1:t} \gets$ $\left(\mathcal D_{t-m+1:t-1}, \mathcal D_{t:t}\right)$, with $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$ `# drops step t - m`
> 2. **learn ($g$):** `# SL: same update, with x alone`
>     - **if** $t \in \mathcal U$ **then**
>         - $\phi_{t} \gets$ $\phi$ fit to the steps seen, $1, \ldots, t$ `# fixed features ignore them`
>         - **if** batch **then** $\theta \gets \theta_{0}$, **else** $\theta \gets \theta_{t-1}$
>         - $\theta_{t} \gets$ $\mathrm{update}(\theta, \mathcal D_{t-m+1:t})$, each sample $(s, x_{s}, y_{s})$ entering as $\left(\phi_{t}(s), x_{s}, y_{s}\right)$
>     - **else** $\phi_{t} \gets \phi_{t-1}$ and $\theta_{t} \gets \theta_{t-1}$
> 3. **predict ($f$):** `# SL: predict from x alone`
>     - **for** $s = t + 1, t + 2, \ldots$ **do**  $\hat y_{s} = \arg\max_{y} f(y \mid \phi_{t}(s),x_{s};\theta_{t})$ **end for**

**end for**

With $m = t$, a batch learner fits on every sample so far, $\mathcal D_{1:t}$.

An online learner keeps only its latest $m$ samples, but fits its time features to every step seen. Each update recomputes the features of the buffer's samples under $\phi_{t}$. A window that moves therefore changes the features of samples the parameters have already trained on.

A step may hold several samples or none. The online buffer then counts samples, not steps. Perceive ($h$) keeps the latest $m$ samples, or every sample of step $t$ when it holds more than $m$. At a step with no samples, an online learner skips learn ($g$): $\theta_{t} \gets \theta_{t-1}$. A batch learner still fits at each checkpoint once it holds a sample, since its data may have grown since the last one.

## Algorithm: $\mathrm{update}$

The learn ($g$) step of both learners. It repeats $\mathrm{iterate}$, one iteration of training.

**Input:**

- $\theta^{(0)} \in \Theta$: starting parameters
- $\mathcal S$, in $\left(\Phi \times \mathcal X \times \mathcal Y\right)^{\ast}$: samples, in step order
- $v \in (0, 1)$: the held-out share
- $I \in \mathbb Z_{>0}$: the most iterations
- $Q \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$: patience. $Q = \infty$ searches all $I$ iterations
- $I_{0} \in \lbrace 0, \ldots, I\rbrace$: the fewest iterations the search may choose
- $\delta \in [0, \infty)$: tolerance

**Output:**

- $\theta \in \Theta$: parameters

<!-- step: batch.hold_out -->
<!-- step: batch.choose_epochs -->
<!-- step: batch.choose_iterations -->
<!-- step: batch.refit -->
<!-- step: batch.keep_best -->
<!-- step: online.hold_out -->
<!-- step: online.choose_steps -->
<!-- step: online.refit -->

> 1. **hold out:** $r$ units, the share $v$ of the units in $\mathcal S$, rounded up. A unit is a step in batch, so a step's samples stay together, and a sample online `# SL: draws the r units uniformly without replacement`
>     - $\mathcal D^{\mathrm{o}}$ holds the samples of the last $r$ units, and $\mathcal D^{\mathrm{i}}$ holds the rest
> 2. **early stop:** `# SL: keep every iteration through the stop`
>     - **for** $i = 0, 1, \ldots, I$ **do**
>         - **if** $i \ge 1$ **then** $\theta^{(i)} \gets$ $\mathrm{iterate}(\theta^{(i-1)}, \mathcal D^{\mathrm{i}})$ `# an MLP: one epoch. Boosted trees: one more tree`
>         - $L_{i} \gets$ the mean over the $r$ held-out units of each unit's mean of $\ell^{\mathrm o}(f(\cdot \mid \phi, x; \theta^{(i)}), y)$ `# the held-out loss. Batch: L_0 is infinite`
>         - **if** $i < I_{0}$ **then** $m_{i} \gets \infty$, and go on to the next $i$ `# too early to choose or to count against patience`
>         - $m_{i} \gets \min_{I_{0} \le i' \le i} L_{i'}$
>         - **if** $i \ge I_{0} + Q$ and $L_{i'} > m_{i'-1} - \delta$ for each $i' = i - Q + 1, \ldots, i$ **then break**
>     - **end for**, with $\bar I$ the last $i$ the loop ran
>     - $i^{\ast} \gets \arg\min_{I_{0} \le i \le \bar I} L_{i}$, the smallest on ties
> 3. **refit:** $\theta \gets \theta^{(0)}$ `# SL: keeps the best iteration, trained without the held-out samples`
>     - **for** $i = 1, \ldots, i^{\ast}$ **do** $\theta \gets \mathrm{iterate}(\theta, \mathcal S)$ **end for**

The online learner always refits. Its search and its refit both start from the last parameters, and $I$ is its most epochs. An epoch over the buffer is one optimizer step when the buffer fits in one batch.

The batch MLP and the boosted trees stop by patience, with $Q$ as `n_iter_no_change` and $\delta$ as `tol`. The batch MLP, the Transformer and the GRU take $I_{0}$ as `min_iter`, default 0. The trees and the online MLP take $I_{0} = 0$. The trees default to $Q = \infty$, and the online MLP always takes it: they search all $I$ iterations and keep the best. The trees boost all $I$ trees before the search, so their patience changes $i^{\ast}$ but saves no compute. Patience never finds a lower $L_{i^{\ast}}$, since the loop without it searches a superset of the iterations.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop, with `mode="batch"` or in online mode, and {class}`prolearn.prospective.ProspectiveClassifier` around the model. A batch `fit` takes `span=(1, t)`, the steps seen, so $\phi_{t}$ fits to steps $1, \ldots, t$ even when step $t$ or the first steps hold no samples. {class}`prolearn.nn.TorchMLPClassifier` gives $\mathrm{update}$ as `fit` in batch mode and as `partial_fit` online, each taking `early_stopping`, `validation_fraction` and `validation_loss`, which sets $\ell^{\mathrm o}$: `"zero_one_loss"`, the default, or `"log_loss"`. `"prospective"` holds out the last steps, and `"classical"` draws steps at random. {class}`prolearn.ensemble.HistGradientBoostingClassifier` gives it as `fit`, with the same `validation_loss`. Both take `refit`, default `True`, which refits under either rule in `fit`. `False` keeps the best iteration's fit. `partial_fit` ignores `refit` and always refits. {class}`prolearn.baselines.YDFObliqueClassifier`, boosted trees whose splits weigh a few inputs each, gives it as `fit` with $Q = \infty$ and the prospective hold-out. It needs the `baselines` extra. For ARF, the online learner wraps {class}`prolearn.baselines.ARFClassifier`, whose own update on each new sample takes the place of $\mathrm{update}$. The comments `# step: batch.perceive`, `# step: batch.learn`, `# step: batch.predict`, `# step: batch.hold_out`, `# step: batch.choose_epochs`, `# step: batch.choose_iterations`, `# step: batch.refit`, `# step: batch.keep_best`, `# step: online.perceive`, `# step: online.learn`, `# step: online.predict`, `# step: online.hold_out`, `# step: online.choose_steps` and `# step: online.refit` mark the steps.

(learner-notation)=
## Notation

The prospective learner's own symbols. The rest are on {doc}`the notation page <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $d \in \mathbb Z_{\ge 0}$ | number of time features |
| $\Phi \subset \mathbb R^{d}$ | time embeddings, the values $\phi(s)$ and $\phi_{t}(s)$ take over $t$ and $s$ |
| $\phi : \mathbb Z_{>0} \to \Phi$ | time features of step $s$: harmonic $\left(\sin \omega_{j} s, \cos \omega_{j} s\right)$ for $j = 1, \ldots, J$, polynomial $\left(\tilde s, \ldots, \tilde s^{D}\right)$, or empty, with $d = 0$ |
| $\phi_{t} : \mathbb Z_{>0} \to \Phi$ | the time features fit to steps $1, \ldots, t$. Harmonic features ignore the fit, so $\phi_{t} = \phi$ |
| $D \in \mathbb Z_{>0}$ | the degree of polynomial features |
| $a, b \in \mathbb R$ | the first and last step of a polynomial window, with $a < b$ |
| $\tilde s \in \mathbb R$ | step $s$ scaled by the window: $\tilde s = 2 (s - a) / (b - a) - 1$, so the window maps to $[-1, 1]$ |
| $J = d/2 \in \mathbb Z_{>0}$, $j \in \lbrace 1, \ldots, J\rbrace$ | number of harmonic frequencies, and its index |
| $\omega_{j} \in (0, \pi]$ | harmonic frequency, $\omega_{j} = \pi / j$ |
| $f : \Phi \times \mathcal X \times \Theta \to \mathcal P(\mathcal Y)$ | predictive distribution of the label, written $f(\cdot \mid \phi(t), x; \theta)$ |
| $\mathrm{update} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^{\ast} \to \Theta$ | training from starting parameters, with early stopping. Each sample enters with its time features in place of its step |
```

The symbols of $\mathrm{update}$:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal S \in (\Phi \times \mathcal X \times \mathcal Y)^{\ast}$ | the samples an update trains on, in step order |
| $I \in \mathbb Z_{>0}$, $i \in \lbrace 0, \ldots, I\rbrace$ | the most iterations, and the iteration index. An iteration is an epoch for a batch MLP, a tree for the boosted trees, and one epoch over the buffer for the online MLP, one optimizer step when the buffer fits in one batch |
| $\theta^{(0)} \in \Theta$ | the starting parameters of an update: $\theta_{0}$ for a batch learner, $\theta_{t-1}$ for the online MLP |
| $\theta^{(i)} \in \Theta$ | parameters after iteration $i$ of an update. For the trees, the first $i$ trees |
| $\mathcal D^{\mathrm{i}}, \mathcal D^{\mathrm{o}} \in (\Phi \times \mathcal X \times \mathcal Y)^{\ast}$ | the held-in and held-out samples of an update, which split $\mathcal S$ |
| $v \in (0, 1)$ | the held-out share of the units |
| $r \in \mathbb Z_{>0}$ | the number of held-out units: steps in batch, samples online |
| $\mathrm{iterate} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^{\ast} \to \Theta$ | $\mathrm{iterate}(\theta, \mathcal S)$ is the parameters one iteration on from $\theta$, on samples $\mathcal S$ |
| $L_{i} \in [0, \infty]$ | held-out loss after iteration $i$: the mean over the held-out units of each unit's mean of $\ell^{\mathrm o}$. A batch update sets $L_{0} = \infty$ |
| $m_{i} \in [0, \infty]$ | the least held-out loss through iteration $i$ |
| $\bar I \in \lbrace 0, \ldots, I\rbrace$ | the last iteration the early stop ran |
| $i^{\ast} \in \lbrace 0, \ldots, I\rbrace$ | the iteration with the least $L_{i}$ |
| $Q \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$ | patience. $Q = \infty$ searches all $I$ iterations |
| $I_{0} \in \lbrace 0, \ldots, I\rbrace$ | the fewest iterations the search may choose. Iterations before it count neither as chosen nor against patience |
| $\delta \in [0, \infty)$ | tolerance |
```

(arch-mlp)=
## Architecture: Pro-MLP and MLP

```{image} architectures/mlp.svg
:alt: Pro-MLP, a two-layer ReLU network on x and 50 harmonic features of the step
:class: schematic
```

*__Figure 1.__ Pro-MLP is a two-layer ReLU network on $x$ and 50 harmonic features $\phi$ of the step. The step enters only through the fixed features $\sin \omega_{j} t$ and $\cos \omega_{j} t$, with $\omega_{j} = \pi / j$. MLP drops that branch and keeps 1,186 of the 2,786 weights. {class}`prolearn.nn.TorchMLPClassifier` builds it.*

The figure's symbols, with $P = 1$ input, $L = 2$ labels and $d = 50$ time features:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $x \in \mathbb R$, $s \in \mathbb Z_{>0}$ | a sample's input and step |
| $\mathrm{standardize} : \mathbb R \to \mathbb R$ | subtracts the training inputs' mean and divides by their standard deviation |
| $\omega_{j} \in (0, \pi]$, $j \in \lbrace 1, \ldots, 25\rbrace$ | harmonic frequency $\pi / j$. The sines and cosines together are $\phi(s) \in \mathbb R^{50}$ |
| $W_{1} \in \mathbb R^{32 \times 51}$, $b_{1} \in \mathbb R^{32}$ | weights and bias of the first hidden layer. For MLP, $W_{1} \in \mathbb R^{32 \times 1}$ |
| $W_{2} \in \mathbb R^{32 \times 32}$, $b_{2} \in \mathbb R^{32}$ | weights and bias of the second hidden layer |
| $W_{3} \in \mathbb R^{2 \times 32}$, $b_{3} \in \mathbb R^{2}$ | weights and bias of the output layer |
| $f(\cdot \mid \phi(s), x) \in \mathcal P(\mathcal Y)$ | the predicted label distribution |
```
