# Evaluating a learner over time

## Algorithm: evaluation over time

Runs a learner along one stream, and at each checkpoint scores it on the futures that continue the stream from that step.

**Input:**

- a learner with perceive ($h$), learn ($g$) and predict ($f$) steps
- a stream and its futures, drawn with a seed
- a mode: batch or online
- $\mathcal C$: the checkpoints
- $H$ and $w_{\Delta}$: the horizon and the offset weights
- $K$: the number of futures

**Output:**

- $\hat R_{t}$ for each $t \in \mathcal C$: prospective risk
- $c_{t}$ for each $t \in \mathcal C$ with $t > 0$: instantaneous risk

draw the stream $\left(x_{t}, y_{t}\right)$, for $t \le T$, with the seed

**if** $0 \in \mathcal C$ **then** $\hat R_{0} \gets$ the prospective risk of $\theta_{0}$, as in step 2 with $t = 0$, with no instantaneous risk, since step 0 has no samples

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: evaluate.learn -->
<!-- step: evaluate.prospective -->
<!-- step: evaluate.instantaneous -->

> 1. **learn:**
>     - run the learner's perceive ($h$) and learn ($g$) steps on $\left(x_{t}, y_{t}\right)$
>
> **if** $t \in \mathcal C$ **then**
>
> > 2. **prospective risk:**
> >     - draw $K$ futures, $x_{t+\Delta}^{(k)}$ and $y_{t+\Delta}^{(k)}$ for $\Delta \le H$ and $k = 1, \ldots, K$, each continued from the same past
> >     - $\hat y_{t+\Delta}^{(k)} = \arg\max_{y}$ $f(y \mid \phi(t+\Delta), x_{t+\Delta}^{(k)}; \theta_{t})$ for each $k$ and $\Delta$
> >     - $\hat R_{t} \gets \frac{1}{K} \sum_{k=1}^{K}$ $\sum_{\Delta = 1}^{H} w_{\Delta}$ $\mathbf 1\lbrace \hat y_{t+\Delta}^{(k)}$ $\ne y_{t+\Delta}^{(k)}\rbrace$
> > 3. **instantaneous risk:**
> >     - $\hat y_{t} = \arg\max_{y}$ $f(y \mid \phi(t), x_{t}; \theta_{t-1})$
> >     - $c_{t} \gets \mathbf 1\lbrace \hat y_{t} \ne y_{t}\rbrace$
>
> **end if**

**end for**

`# SL:` ordinary supervised learning evaluates test error on held-out data from one distribution. Here the held-out data are the future of the same stream.

**Futures in the experiments.** The experiment scripts take one of the $K$ futures from checkpoint $t$ from the stream itself, its steps $t + 1$ to $t + H$, and draw the other $K - 1$ fresh from step $t$ on. So each seed draws one stream of $T + H$ steps, and the learner trains on its first $T$.

**Several samples, or none, at a step.** A step's error is the share of its samples predicted wrongly. Prospective risk leaves out future steps with no samples and renormalizes the weights over the rest. Instantaneous risk is null at a step with no samples. It is also null at a batch learner's first checkpoint after step 0, since $\theta_{t-1}$ is then still $\theta_{0}$, which checkpoint 0 scores.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop. It predicts the samples of step $t$ before the learn ($g$) step, so that instantaneous risk uses $\theta_{t-1}$. The futures come from the same call that draws the stream, such as {func}`prolearn.datasets.make_bernoulli`. The comments `# step: evaluate.learn`, `# step: evaluate.prospective` and `# step: evaluate.instantaneous` mark the steps.

**Resume.** A stopped run resumes after its last finished checkpoint $c$, outside the algorithm above. A batch learner fits from new parameters at each checkpoint, with a seed that fixes its draws, so refitting on every sample to $c$ gives back $\theta_{c}$. An online learner's $\theta_{c}$ depends on every update before it, so it saves its state at each checkpoint with `save`, random generator included, and a resumed run loads it with `load`. Its buffer depends only on the stream, so it is refilled, not saved. The experiment scripts save each checkpoint with `RunFolder`, in `experiments/run_folder.py`. A save writes a completion marker last, so a resume skips a save cut short.
