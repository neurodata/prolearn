# Evaluating a learner over time

**Input:** any supervised learner with perceive ($h$), learn ($g$) and predict ($f$) steps; a stream and its futures; a mode; checkpoints $\mathcal C$; weights $w_{\Delta}$; a horizon $H$; a number $K$ of futures; a seed

**Output:** a result file with prospective and instantaneous risk at each checkpoint, and the resource readings

draw the stream $\left(x_{t}, y_{t}\right)$, for $t \le T$, with the seed

**if** the run stopped after a finished checkpoint $c$ **then**

<!-- step: evaluate.resume -->

> restore the records to $c$ and the learn ($g$) totals at $c$
>
> **batch:** $\theta_{c} \gets g(\text{every sample to step } c)$, not metered, since the totals already hold it
>
> **online:** load $\theta_{c}$, the state saved at $c$, and refill the buffer with the latest samples to step $c$
>
> start the loop below at $t = c + 1$

**else if** $\mathcal C \ni 0$ **then** record the prospective risk of $\theta_{0}$, as in step 2 with $t = 0$, and a null instantaneous risk, since step 0 has no samples

**end if**

**for** $t = 1, 2, \ldots, T$ **do**

<!-- step: evaluate.learn -->
<!-- step: evaluate.prospective -->
<!-- step: evaluate.instantaneous -->
<!-- step: evaluate.record -->

> 1. run the learner's perceive ($h$) and learn ($g$) steps on $\left(x_{t}, y_{t}\right)$, metering learn ($g$)
>
> **if** $t \in \mathcal C$ **then**
>
> > 2. **prospective risk:** draw $K$ futures, $x_{t+\Delta}^{(k)}$ and $y_{t+\Delta}^{(k)}$ for $\Delta \le H$ and $k = 1, \ldots, K$, each continued from the same past. Then, metering predict ($f$):
> >     - $\hat y_{t+\Delta}^{(k)} = \arg\max_{y}$ $f(y \mid \phi(t+\Delta), x_{t+\Delta}^{(k)}; \theta_{t})$ for each $k$ and $\Delta$
> >     - $\hat R_{t} \gets \frac{1}{K} \sum_{k=1}^{K}$ $\sum_{\Delta = 1}^{H} w_{\Delta}$ $\mathbf 1\lbrace \hat y_{t+\Delta}^{(k)}$ $\ne y_{t+\Delta}^{(k)}\rbrace$
> > 3. **instantaneous risk:**
> >     - $\hat y_{t} = \arg\max_{y}$ $f(y \mid \phi(t), x_{t}; \theta_{t-1})$
> >     - $c_{t} \gets \mathbf 1\lbrace \hat y_{t} \ne y_{t}\rbrace$
> > 4. record the risks, and the learn ($g$), predict ($f$) and memory readings at $t$
> > 5. save the record and the learn ($g$) totals, and an online learner's $\theta_{t}$, so a stopped run can resume after $t$
>
> **end if**

**end for**

write the result file, with the Bayes and chance levels when they are known

`# SL:` ordinary supervised learning evaluates test error on held-out data from one distribution. Here the held-out data are the future of the same stream.

**Several samples, or none, at a step.** A step's error is the share of its samples predicted wrongly. Prospective risk leaves out future steps with no samples and renormalizes the weights over the rest. Instantaneous risk is null at a step with no samples. It is also null at a batch learner's first checkpoint after step 0, since $\theta_{t-1}$ is then still $\theta_{0}$, which checkpoint 0 scores.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs the loop. It predicts the samples of step $t$ before the learn ($g$) step, so that instantaneous risk uses $\theta_{t-1}$. The futures come from the same call that draws the stream, such as {func}`prolearn.datasets.make_bernoulli`. The comments `# step: evaluate.learn`, `# step: evaluate.prospective`, `# step: evaluate.instantaneous`, `# step: evaluate.record` and `# step: evaluate.resume` mark the steps.

**Resume.** A batch learner fits from new weights at each checkpoint, with a seed that fixes its draws, so refitting on every sample to $c$ gives back $\theta_{c}$. An online learner's $\theta_{c}$ depends on every update before it, so it saves its state at each checkpoint with `save` and loads it with `load`, including the random generator its updates draw from. Its buffer depends only on the stream, so it is refilled, not saved. The experiment scripts save each checkpoint with `RunFolder`, in `experiments/run_folder.py`. A save writes a completion marker last, so a resume skips a save cut short.
