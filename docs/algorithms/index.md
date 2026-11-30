# Algorithms

Each page gives one algorithm as pseudocode, with a link to the code that implements it. The pages use the notation below.

```{toctree}
:maxdepth: 1

batch
online
transformer
evaluate
```

## Notation

### Learners and evaluation

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal X$ | input space |
| $\mathcal Y$ | label space, a finite set |
| $\mathbb Z$ | integers. $\mathbb Z_{>0}$ is $\lbrace 1, 2, \ldots\rbrace$, and $\mathbb Z_{\ge 0}$ adds 0 |
| $\mathbb R$ | real numbers |
| $\mathcal A^*$ | finite sequences over a set $\mathcal A$ |
| $\mathcal P(\mathcal A)$ | probability distributions on a set $\mathcal A$ |
| $T \in \mathbb Z_{>0}$ | number of steps |
| $t, s, r \in \lbrace 1, \ldots, T\rbrace$ | time steps |
| $\Delta \in \mathbb Z_{>0}$ | future offset |
| $x_{t} \in \mathcal X$, $y_{t} \in \mathcal Y$ | input and label at step $t$ |
| $\hat y_{t} \in \mathcal Y$ | predicted label for step $t$ |
| $d \in \mathbb Z_{\ge 0}$ | number of time features |
| $\Phi$ | time embeddings, the set $\lbrace \phi(t) : t \in \mathbb Z_{>0}\rbrace \subset \mathbb R^{d}$ |
| $\phi : \mathbb Z_{>0} \to \Phi$ | time features: harmonic $(\sin \omega_{j} t, \cos \omega_{j} t)$ for $j = 1, \ldots, J$, or empty, with $d = 0$ |
| $J = d/2 \in \mathbb Z_{>0}$, $j \in \lbrace 1, \ldots, J\rbrace$ | number of harmonic frequencies, and its index |
| $\omega_{j} \in (0, \pi]$ | harmonic frequency, $\omega_{j} = \pi / j$ |
| $\mathcal D_{s:t} \in (\Phi \times \mathcal X \times \mathcal Y)^*$ | the samples of steps $s$ through $t$, with their time features: $(\phi(r), x_{r}, y_{r})$ for $r = s, \ldots, t$ |
| $\Theta$ | parameter space of $f$ |
| $\theta_{t} \in \Theta$ | parameters after step $t$ |
| $f : \Phi \times \mathcal X \times \Theta \to \mathcal P(\mathcal Y)$ | predictive distribution of the label, written $f(\cdot \mid \phi(t), x; \theta)$ |
| $\ell : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | training loss, such as cross-entropy |
| $\mathrm{predict} : \Theta \times \Phi \times \mathcal X \to \mathcal Y$ | the predict ($f$) step: $\arg\max_{y} f(y \mid \phi(s), x; \theta)$ |
| $\mathrm{fit} : (\Phi \times \mathcal X \times \mathcal Y)^* \to \Theta$ | training from scratch |
| $\mathrm{partial\_fit} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^* \to \Theta$ | one online update |
| $\mathcal M_{t} \in (\Phi \times \mathcal X \times \mathcal Y)^*$ | the online learner's buffer after step $t$ |
| $\mathcal C \subseteq \lbrace 0, \ldots, T\rbrace$ | checkpoints, the steps at which the learner is evaluated. Checkpoint 0 evaluates $\theta_{0}$, before any data |
| $m \in \mathbb Z_{>0}$ | buffer size, 8 by default |
| $\eta \in (0, \infty)$ | step size: constant 0.1 for the batch MLP's SGD and the online MLP's AdaGrad |
| $N_{t} \in \mathbb Z_{\ge 0}$, $n \in \lbrace 1, \ldots, N_{t}\rbrace$ | number of samples at step $t$, and its index, when a step has several or none |
```

### Batch fit only

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $I \in \mathbb Z_{>0}$, $i \in \lbrace 1, \ldots, I\rbrace$ | the most iterations, 100, and the iteration index. An iteration is an epoch for an MLP and a tree for the trees |
| $\theta^{(i)} \in \Theta$ | parameters after iteration $i$ of a fit. For the trees, the first $i$ trees |
| $\theta^{(0)} \in \Theta$ | initialized parameters, before any iteration |
| $\mathcal D^{\mathrm{i}}, \mathcal D^{\mathrm{o}}$ | the held-in and held-out samples of a fit |
| $r \in \mathbb Z_{>0}$ | the number of held-out steps |
| $\mathrm{update}(\theta, \mathcal S) \in \Theta$ | the parameters one iteration on from $\theta$, on samples $\mathcal S$ |
| $L_{i} \in [0, \infty)$ | held-out loss after iteration $i$ |
| $m_{i} \in [0, \infty]$ | the least held-out loss through iteration $i$, with $m_{0} = \infty$ |
| $\bar I \in \lbrace 1, \ldots, I\rbrace$ | the last iteration the early stop ran |
| $i^{\ast} \in \lbrace 1, \ldots, I\rbrace$ | the iteration with the least $L_{i}$ |
| $Q \in \mathbb Z_{>0}$ | patience: 10 for an MLP, $Q = I$ for the trees |
| $\delta \in [0, \infty)$ | tolerance: $\delta = 10^{-4}$ for an MLP, $\delta = 0$ for the trees |
```

### Online MLP only

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $G_{t}$ | AdaGrad's sum of squared gradients after step $t$: one nonnegative real per entry of $\theta$, all 0 at $t = 0$ |
| $J_{\mathcal S} : \Theta \to [0, \infty)$ | training loss on a set of samples $\mathcal S$: $J_{\mathcal S}(\theta)$ is the mean over $\mathcal S$ of $\ell(f(\cdot \mid \phi(s), x; \theta), y)$ |
| $\lambda \in [0, \infty)$ | weight decay, $\lambda = 10^{-5}$ |
| $\epsilon \in (0, \infty)$ | AdaGrad's offset, $\epsilon = 10^{-10}$ |
| $g$, $u$ | one step's gradient and its scaled direction, each with an entry per entry of $\theta$ |
| $\odot$, $\oslash$, $\sqrt{\cdot}$ | entrywise product, division and square root |
```

### Evaluation only

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $H \in \mathbb Z_{>0}$ | horizon, the largest offset evaluated |
| $w_{\Delta} \in [0, 1]$ | weight of offset $\Delta \le H$. Nonincreasing in $\Delta$, summing to 1 |
| $K \in \mathbb Z_{>0}$, $k \in \lbrace 1, \ldots, K\rbrace$ | number of futures, and its index |
| $x^{(k)}_{t+\Delta} \in \mathcal X$, $y^{(k)}_{t+\Delta} \in \mathcal Y$ | input and label in future $k$ |
| $\hat y^{(k)}_{t+\Delta} \in \mathcal Y$ | predicted label in future $k$ |
| $\hat R_{t} \in [0, 1]$ | estimated prospective risk |
| $c_{t} \in [0, 1]$ | instantaneous cost: 0 or 1 with one sample |
```

### Transformer

Used by {doc}`the Transformer <transformer>`. The Transformer also uses $H$ and $w_{\Delta}$ from the evaluation table, to choose its training offsets. The symbols $f$ and $\mathcal M_{t}$ keep their roles, with the signatures below.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal T$ | timestamped samples, the set $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ of a step, an input and a label |
| $C \in \mathbb Z_{>0}$ | context length, the number of samples a context holds |
| $\mathcal K_{r} \in \mathcal T^{\ast}$ | context at step $r$: the latest $C$ samples through $r$, each as $\left(s, x_{s}, y_{s}\right)$ with its raw step $s$ |
| $f : \mathbb Z_{>0} \times \mathcal X \times \mathcal T^{\ast} \times \Theta \to \mathcal P(\mathcal Y)$ | the Transformer's predictive distribution of a query's label at step $s$ with input $x$, given a context $\mathcal K$, written $f(\cdot \mid s, x, \mathcal K; \theta)$ |
| $L_{t} : \Theta \to [0, \infty)$ | the batch Transformer's training loss on the samples through step $t$ |
| $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ | offset drawn for the online Transformer's training query at step $s$ |
| $\mathcal M_{t} \in \mathcal T^{\ast}$ | the online Transformer's buffer after step $t$ |
```
