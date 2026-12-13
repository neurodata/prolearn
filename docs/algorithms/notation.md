# Notation

The pseudocode pages use these symbols.

## Learners and evaluation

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
| $\phi : \mathbb Z_{>0} \to \Phi$ | time features: harmonic $(\sin \omega_{j} t, \cos \omega_{j} t)$ for $j = 1, \ldots, J$, polynomial $(P_{1}(\tilde t), \ldots, P_{D}(\tilde t))$, or empty, with $d = 0$ |
| $D \in \mathbb Z_{>0}$, $P_{k}$ | the degree of polynomial features, and the polynomial of degree $k$: the power $\tilde t^{k}$, or the Legendre polynomial |
| $\tilde t \in \mathbb R$ | the step scaled by a window $(a, b)$: $\tilde t = 2 (t - a) / (b - a) - 1$, so the window maps to $[-1, 1]$ |
| $J = d/2 \in \mathbb Z_{>0}$, $j \in \lbrace 1, \ldots, J\rbrace$ | number of harmonic frequencies, and its index |
| $\omega_{j} \in (0, \pi]$ | harmonic frequency, $\omega_{j} = \pi / j$ |
| $\mathcal D_{s:t} \in (\Phi \times \mathcal X \times \mathcal Y)^*$ | the samples of steps $s$ through $t$, with their time features: $(\phi(r), x_{r}, y_{r})$ for $r = s, \ldots, t$ |
| $\Theta$ | parameter space of $f$ |
| $\theta_{t} \in \Theta$ | parameters after step $t$ |
| $f : \Phi \times \mathcal X \times \Theta \to \mathcal P(\mathcal Y)$ | predictive distribution of the label, written $f(\cdot \mid \phi(t), x; \theta)$ |
| $\ell : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | training loss, such as cross-entropy |
| $\ell^{\mathrm o} : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | validation loss, the loss early stopping scores on the held-out samples: $\ell_{0\text{-}1}$ by default, or the cross-entropy |
| $\ell_{0\text{-}1}(p, y) \in \lbrace 0, 1\rbrace$ | 0-1 loss: $1$ when $\arg\max_{y'} p(y') \ne y$, else $0$ |
| $\mathrm{predict} : \Theta \times \Phi \times \mathcal X \to \mathcal Y$ | the predict ($f$) step: $\arg\max_{y} f(y \mid \phi(s), x; \theta)$ |
| $\mathrm{fit} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^* \to \Theta$ | training from starting parameters, with early stopping |
| $\mathcal C \subseteq \lbrace 0, \ldots, T\rbrace$ | checkpoints, the steps at which the learner is evaluated. Checkpoint 0 evaluates $\theta_{0}$, before any data |
| $m \in \mathbb Z_{>0}$ | the buffer size, in steps: $m = t$ for a batch learner. A range $\mathcal D_{s:t}$ with $s < 1$ starts at step 1, as for an online learner while $t < m$ |
| $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the update steps, at which learn ($g$) calls $\mathrm{fit}$ |
| $N_{t} \in \mathbb Z_{\ge 0}$, $n \in \lbrace 1, \ldots, N_{t}\rbrace$ | number of samples at step $t$, and its index, when a step has several or none |
```

## Fit only

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal S \in (\Phi\times\mathcal X\times\mathcal Y)^{\ast}$ | the samples a fit trains on, in step order |
| $I \in \mathbb Z_{>0}$, $i \in \lbrace 0, \ldots, I\rbrace$ | the most iterations, and the iteration index. An iteration is an epoch for a batch MLP, a tree for the boosted trees, and one epoch over the buffer for the online MLP, one optimizer step when the buffer fits in one batch |
| $\theta^{(0)} \in \Theta$ | the starting parameters of a fit: $\theta_{0}$ for a batch fit, $\theta_{t-1}$ for the online MLP |
| $\theta^{(i)} \in \Theta$ | parameters after iteration $i$ of a fit. For the trees, the first $i$ trees |
| $\mathcal D^{\mathrm{i}}, \mathcal D^{\mathrm{o}}$ | the held-in and held-out samples of a fit |
| $r \in \mathbb Z_{>0}$ | the number of held-out samples |
| $\mathrm{update}(\theta, \mathcal S) \in \Theta$ | the parameters one iteration on from $\theta$, on samples $\mathcal S$ |
| $L_{i} \in [0, \infty]$ | held-out loss after iteration $i$, the mean of $\ell^{\mathrm o}$ over the held-out samples. A batch fit sets $L_{0} = \infty$ |
| $m_{i} \in [0, \infty]$ | the least held-out loss through iteration $i$ |
| $\bar I \in \lbrace 0, \ldots, I\rbrace$ | the last iteration the early stop ran |
| $i^{\ast} \in \lbrace 0, \ldots, I\rbrace$ | the iteration with the least $L_{i}$ |
| $Q \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$ | patience. $Q = \infty$ searches all $I$ iterations |
| $I_{0} \in \lbrace 0, \ldots, I\rbrace$ | the fewest iterations the search may choose. Iterations before it count neither as chosen nor against patience |
| $\delta \in [0, \infty)$ | tolerance |
```

## Context learners

Used by {doc}`the context learners <transformer>`. A context learner also uses $H$ and $w_{\Delta}$ from the evaluation table, to choose its training offsets. The symbol $f$ keeps its role, with the signature below. A sample keeps its raw step in place of its time features: $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal T$ | timestamped samples, the set $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ of a step, an input and a label |
| $C \in \mathbb Z_{>0}$ | context length, the number of samples a context holds |
| $\mathcal K_{r} \in \mathcal T^{\ast}$ | context at step $r$: the latest $C$ samples through $r$, each as $\left(s, x_{s}, y_{s}\right)$ with its raw step $s$ |
| $f : \mathbb Z_{>0} \times \mathcal X \times \mathcal T^{\ast} \times \Theta \to \mathcal P(\mathcal Y)$ | the context learner's predictive distribution of a query's label at step $s$ with input $x$, given a context $\mathcal K$, written $f(\cdot \mid s, x, \mathcal K; \theta)$ |
| $B \in \mathbb Z_{>0}$ | the number of queries in an online update |
| $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ | offset drawn for the online context learner's training query at step $s$ |
```

## GRU only

Used by {ref}`the GRU <step-gru>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $P \in \mathbb Z_{>0}$ | the input's width, with $\mathcal X \subseteq \mathbb R^{P}$ |
| $L = \vert \mathcal Y \vert \in \mathbb Z_{>0}$ | the number of labels |
| $M \in \mathbb Z_{>0}$ | the cell's state size |
| $t_{0} \in \lbrace 1, \ldots, t\rbrace$ | the step of the context's oldest sample |
| $e : \mathcal Y \to \lbrace 0, 1\rbrace^{L}$ | one-hot code of a label |
| $\mathcal V$ | step inputs, the set $\mathbb R^{P} \times \lbrace 0, 1\rbrace^{L} \times \lbrace 0, 1\rbrace$ |
| $v_{r} \in \mathcal V$ | the input of step $r$. Its last coordinate, the empty flag, is zero |
| $v^{\varnothing} \in \mathcal V$ | the empty input: zeros, with an empty flag of one |
| $z_{r} \in \mathbb R^{M}$ | the cell's state after step $r$ |
| $\gamma$ | the GRU cell, from $\mathbb R^{M} \times \mathcal V \times \Theta^{c}$ to $\mathbb R^{M}$ |
| $\eta$ | the head, from $\mathbb R^{M} \times \mathcal X \times \Theta^{h}$ to $\mathbb R^{L}$, a network that returns logits, for example an MLP |
| $\Theta^{c}$, $\Theta^{h}$ | the cell's and the head's parameter spaces, with $\Theta = \Theta^{c} \times \Theta^{h}$ |
```

## TF only

Used by {ref}`TF <rope-tf>`. It also uses $L$, $t_{0}$ and $e$ from the GRU table.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $D \in \mathbb Z_{>0}$ | the token width |
| $m \in \mathbb R^{L}$ | the learned code that stands in for the query's unknown label |
| $\alpha$ | the embedding, from $\mathcal X \times \mathbb R^{L} \times \Theta^{a}$ to $\mathbb R^{D}$ |
| $a_{r} \in \mathbb R^{D}$ | the token of the context sample at step $r$, or of the query when $r = s$ |
| $\mathcal A_{s}$ | the tokens $a_{r}$ for $r = t_{0}, \ldots, t$ and $r = s$, each with its offset $s - r$ from the query |
| $\beta$ | one Transformer block with rotary attention, from $\mathbb R^{D} \times (\mathbb R^{D} \times \mathbb Z_{\ge 0})^{\ast} \times \Theta^{b}$ to $\mathbb R^{D}$ |
| $\omega_{k} \in (0, \pi]$ | the rotary frequency of pair $k$ of each query and key |
| $q \in \mathbb R^{D}$ | the query's summary that the head reads |
| $\eta$ | the head, from $\mathbb R^{D} \times \Theta^{h}$ to $\mathbb R^{L}$, which returns logits |
| $\Theta^{a}$, $\Theta^{b}$, $\Theta^{h}$ | the embedding's, the block's and the head's parameter spaces |
```

## Tuning only

Used by {doc}`the tuning <tuning>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $a$ | an architecture: a network's layers and widths, or the trees' leaves and count |
| $P(a) \in \mathbb Z_{>0}$ | the size of architecture $a$: a network's parameters at the setting's input width, or the trees' nodes |
| $P^{\ast} \in \mathbb Z_{>0}$ | the target size |
| $\varepsilon \in [0, 1)$ | the size tolerance, as a share of $P^{\ast}$ |
| $\nu \in \mathbb Z_{>0}$ | leaves per tree |
| $u \in \lbrace 1, 2\rbrace$ | the round of the search |
| $j \in \lbrace 1, 2, 3\rbrace$ | the axis of the grid |
| $\Lambda_{j}^{(u)} \subset \mathbb R$ | the values of axis $j$ in round $u$ |
| $\rho_{j} \in (1, \infty)$ | the ratio between neighboring values of $\Lambda_{j}^{(1)}$ |
| $\mathcal G_{u}$ | the grid of round $u$, the product of its three axes' values |
| $\lambda \in \mathcal G_{u}$ | a cell, one value on each axis |
| $E_{u} \in \mathbb Z_{>0}$, $e \in \lbrace 1, \ldots, E_{u}\rbrace$ | the seeds per cell in round $u$, and the seed |
| $\hat R(\lambda, e) \in [0, 1]$ | the risk of cell $\lambda$ with seed $e$, on fresh test samples |
| $\bar R(\lambda) \in [0, 1]$ | the mean of $\hat R(\lambda, e)$ over seeds |
| $\lambda^{(u)}$, $\lambda^{\ast}$ | the best cell of round $u$, and the recipe |
```
