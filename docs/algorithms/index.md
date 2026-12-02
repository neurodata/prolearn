# Algorithms

Each page gives one algorithm as pseudocode, with a link to the code that implements it. The pages use the notation below.

```{toctree}
:maxdepth: 1

learner
transformer
gru
evaluate
forecaster
arf-flops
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
| $\mathrm{predict} : \Theta \times \Phi \times \mathcal X \to \mathcal Y$ | the predict ($f$) step: $\arg\max_{y} f(y \mid \phi(s), x; \theta)$ |
| $\mathrm{fit} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^* \to \Theta$ | training from starting parameters, with early stopping |
| $\mathcal C \subseteq \lbrace 0, \ldots, T\rbrace$ | checkpoints, the steps at which the learner is evaluated. Checkpoint 0 evaluates $\theta_{0}$, before any data |
| $m \in \mathbb Z_{>0}$ | the buffer size, in steps: $m = t$ for a batch learner. A range $\mathcal D_{s:t}$ with $s < 1$ starts at step 1, as for an online learner while $t < m$ |
| $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the update steps, at which learn ($g$) calls $\mathrm{fit}$ |
| $N_{t} \in \mathbb Z_{\ge 0}$, $n \in \lbrace 1, \ldots, N_{t}\rbrace$ | number of samples at step $t$, and its index, when a step has several or none |
```

### Fit only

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
| $L_{i} \in [0, \infty]$ | held-out loss after iteration $i$. A batch fit sets $L_{0} = \infty$ |
| $m_{i} \in [0, \infty]$ | the least held-out loss through iteration $i$ |
| $\bar I \in \lbrace 0, \ldots, I\rbrace$ | the last iteration the early stop ran |
| $i^{\ast} \in \lbrace 0, \ldots, I\rbrace$ | the iteration with the least $L_{i}$ |
| $Q \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$ | patience. $Q = \infty$ searches all $I$ iterations |
| $\delta \in [0, \infty)$ | tolerance |
```

### Transformer

Used by {doc}`the Transformer <transformer>`. The Transformer also uses $H$ and $w_{\Delta}$ from the evaluation table, to choose its training offsets. The symbol $f$ keeps its role, with the signature below. A sample keeps its raw step in place of its time features: $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal T$ | timestamped samples, the set $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ of a step, an input and a label |
| $C \in \mathbb Z_{>0}$ | context length, the number of samples a context holds |
| $\mathcal K_{r} \in \mathcal T^{\ast}$ | context at step $r$: the latest $C$ samples through $r$, each as $\left(s, x_{s}, y_{s}\right)$ with its raw step $s$ |
| $f : \mathbb Z_{>0} \times \mathcal X \times \mathcal T^{\ast} \times \Theta \to \mathcal P(\mathcal Y)$ | the Transformer's predictive distribution of a query's label at step $s$ with input $x$, given a context $\mathcal K$, written $f(\cdot \mid s, x, \mathcal K; \theta)$ |
| $B \in \mathbb Z_{>0}$ | the number of queries in an online update |
| $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ | offset drawn for the online Transformer's training query at step $s$ |
```

### GRU

Used by {doc}`the GRU <gru>`, with the Transformer's symbols above. Its $f$ takes the same arguments as the Transformer's.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\left(x_{(i)}, y_{(i)}\right)$ | the $i$th sample of a context, oldest first, for $i = 1, \ldots, C$ |
| $e(y) \in \lbrace 0, 1\rbrace^{\lvert \mathcal Y \rvert}$ | the one-hot vector of label $y$ |
| $\mathbf h_{i}$ | the GRU's state after it reads the $i$th sample, of width `hidden_size`. $\mathbf h_{0} = 0$ |
| $\mathrm{GRU}_{\theta}$ | one step of a two-layer GRU, which reads a state and a sample and returns the next state |
| $\tau \in \mathbb Z_{\ge 0}$ | the step of a context's latest sample, or 0 for an empty context |
| $v_{\theta}$ | the head: one hidden layer of width 64 with a ReLU, on the final state, the query's input and a learned embedding of $\min(\Delta, H)$ |
```

### Forecaster

Used by {doc}`the forecaster <forecaster>`. Its symbols hold only on that page.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $c_{0}, c_{1} \in \mathcal Y$ | the two labels, $\mathcal Y = \lbrace c_{0}, c_{1}\rbrace$, in sorted order |
| $u_{r} \in \lbrace 0, 1\rbrace$ | the label series, $u_{r} = \mathbf 1\lbrace y_{r} = c_{1}\rbrace$ |
| $A \in \mathbb Z_{\ge 0}$, $a \in \lbrace 1, \ldots, A\rbrace$ | rows to predict, and the row index |
| $s_{a} \in \mathbb Z_{>0}$, $x_{a} \in \mathcal X$ | the step and input of row $a$ |
| $K \in \mathbb Z_{\ge 0}$, $k \in \lbrace 1, \ldots, K\rbrace$ | continuations among the rows, and the continuation index |
| $\mathcal R_{k} \subseteq \lbrace 1, \ldots, A\rbrace$ | the rows of continuation $k$ |
| $h_{k} \in \mathbb Z_{>0}$ | the steps continuation $k$ forecasts, from $t + 1$ |
| $\tilde x_{r} \in \mathcal X \cup \lbrace \varnothing\rbrace$ | the known input at step $r > t$, or $\varnothing$ when missing |
| $L \in \mathbb Z_{>0}$ | a trained forecaster's context length, the steps it reads before each label |
| $\vartheta_{0}, \vartheta$ | a trained forecaster's initial and fitted weights |
| $g_{\vartheta}$ | a trained forecaster's predictive distribution of the next label, given the labels and inputs before it and the next input |
| $Q$ | the forecaster's median, from a label series, its past inputs and the known inputs ahead to a forecast in $\mathbb R^{h_{k}}$ |
| $q^{(k)} \in \mathbb R^{h_{k}}$ | the median forecast of continuation $k$, indexed by offset |
| $p_{a} \in [0, 1]$ | the probability of $c_{1}$ for row $a$ |
```

### ARF FLOPs

Used by {doc}`the FLOPs of the adaptive random forest <arf-flops>`. Its symbols hold only on that page.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $N \in \mathbb Z_{>0}$, $n \in \lbrace 1, \ldots, N \rbrace$ | number of trees, and the tree index |
| $C \in \mathbb Z_{>1}$ | number of classes |
| $D \in \mathbb Z_{>0}$ | number of features, inputs and time features together |
| $M \in \lbrace 1, \ldots, D \rbrace$ | features each leaf reads, $M = \mathrm{round}(\sqrt{D})$ |
| $\lambda \in \mathbb R_{>0}$ | rate of the Poisson weight |
| $G \in \mathbb R_{>0}$ | grace weight between a leaf's split checks |
| $B \in \mathbb Z_{>0}$ | candidate thresholds per feature in a split check |
| $R \in \mathbb Z_{\ge 0}$ | samples in a call |
| $w_{n} \in \mathbb Z_{\ge 0}$ | the Poisson weight tree $n$ gave the sample |
| $L_{n} \in \mathbb R_{\ge 0}$ | branches on the path of tree $n$ to its leaf |
| $a_{n} \in [0, 1]$ | whether that leaf is active, or its expected value |
| $b_{n} \in \lbrace 0, 1 \rbrace$ | whether tree $n$ has a background tree |
| $\tilde L_{n}, \tilde a_{n}$ | the same for the background tree |
| $Q \in \mathbb Z_{>0}$ | ADWIN's clock, the updates between scans |
| $K \in \mathbb Z_{>0}$ | ADWIN's maximum buckets per level |
| $W_{n} \in \mathbb R_{\ge 0}$ | width of the ADWIN window of tree $n$ |
| $J_{n} \in \mathbb R_{\ge 0}$ | bucket entries a scan visits |
```
