# prolearn

```{image} algorithms/architectures/main_idea.svg
:alt: An agent reads the past and predicts the label at each future step
:class: schematic
```

*__Figure 1.__ The past happened once, and many futures may follow it. Each circle is one sample, an input $x_{s}$ and its label $y_{s}$ at step $s$. The latest samples, with their steps, are $\mathcal D_{t}$. The agent learns, perceives, thinks and decides. It predicts each future label as $\hat y_{s}$, for $s > t$, from the past, the step $s$ and the input $x_{s}$. So its answer to the same input may change with time. After Figure 1 of [De Silva et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/de85d3cff8512f72fd50b862979f1731-Abstract-Conference.html).*

## The core algorithm

**Input:** a stream of steps $t = 1, 2, \ldots$, each with an input $x_{t} \in \mathcal X$ and its label $y_{t} \in \mathcal Y$

**Output:** predictions $\hat y_{s} \in \mathcal Y$ for each future step $s > t$

**Functions:**

- $g$, learn: updates the parameters $\theta$, to lower the loss on later samples
- $h$, perceive: maps the data to the beliefs $b$, the agent's internal representation
- $u$, think: updates the beliefs, and sets how many times it runs, $K_{t} \in \mathbb Z_{\ge 0}$
- $f$, decide: gives each label's probability at a step $s$, from the input and the beliefs

**Setting:** $m \in \mathbb Z_{>0}$, the number of latest samples the agent keeps, up to all of them

initialize $\theta$ and $b_{0}$

**for** $t = 1, 2, \ldots$, with $\mathcal D_{t} =$ $\lbrace \left(r, x_{r}, y_{r}\right) \rbrace_{r = \max(1, t - m + 1)}^{t}$, **do** `# the latest m samples, the new one included, each with its step`

> 1. **learn ($g$):** $\theta \gets g(\theta, b_{t-1}, \mathcal D_{t})$
> 2. **perceive ($h$):** $b_{t} \gets h(\mathcal D_{t}; \theta)$
> 3. **think ($u$):** $b_{t} \gets u(b_{t}, \mathcal D_{t}; \theta)$, $K_{t}$ times
> 4. **decide ($f$):** $\hat y_{s} \gets \arg\max_{y}$ $f(y \mid s, x_{s}, b_{t}; \theta)$ for each $s > t$ `# the step s is an input`

**end for**

The algorithm pages call the agent a learner. {doc}`Context learners <algorithms/context-learner>` think: the GRU once per step, and the Transformer once per attention block. They keep separate beliefs $b_{s}$, and a count $K_{s}$, for each future step $s$. {doc}`Prospective learners <algorithms/learner>`, such as Pro-MLP, Pro-Forest and Pro-OForest, do not think, so $K_{t} = 0$. When these learners learn, they compute the beliefs again from $\mathcal D_{t}$ at each past step, in place of reading $b_{t-1}$. Those pages give each step in full.

## Prospective learning

Prospective learning is supervised learning for a world that changes. Supervised learning typically assumes that past and future data come from one fixed distribution. In practice the process drifts, cycles or switches. A predictor fit to the past does not account for that change.

Reinforcement learning models an agent that acts in a changing world. It formalizes that world as a Markov decision process, fully or partially observed. Prospective learning stays within supervised learning and generalizes its theory and code.

It makes three changes. The agent takes time as an input, so a hypothesis maps a time and an input to a prediction. The loss scores the predictor on future steps, not on the current example. When the agent acts on the world, a counterfactual loss scores the actions it did not take.

Under conditions on the process, prospective empirical risk minimization on past data selects a predictor whose future risk approaches the prospective Bayes risk ([De Silva et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/de85d3cff8512f72fd50b862979f1731-Abstract-Conference.html)). An agent that also acts on the world reaches the Bayes-optimal risk under its own conditions ([Bai et al., 2026](https://proceedings.mlr.press/v331/bai26a.html)).

`prolearn` implements prospective learners in Python. It is in early development. For the ideas, theory and results, see the [slides from the November 2026 Columbia talk](https://neurodata.io/static/docs/talks/prospective-learning-columbia/index.html).

The code for the NeurIPS 2024 paper "Prospective Learning: Learning for a Dynamic Future" is in [neurodata/prolearn0](https://github.com/neurodata/prolearn0).

## Install

```bash
pip install prolearn
```

## Papers

1. De Silva A, Ramesh R, Ungar L, et al. (2023). [Prospective learning: principled extrapolation to the future](https://proceedings.mlr.press/v232/de-silva23a.html). *Conference on Lifelong Learning Agents*, PMLR 232. [PDF](https://proceedings.mlr.press/v232/de-silva23a/de-silva23a.pdf)
2. De Silva A, Ramesh R, Yang R, Yu S, Vogelstein JT, Chaudhari P (2024). [Prospective learning: learning for a dynamic future](https://proceedings.neurips.cc/paper_files/paper/2024/hash/de85d3cff8512f72fd50b862979f1731-Abstract-Conference.html). *Advances in Neural Information Processing Systems* 37. [PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/de85d3cff8512f72fd50b862979f1731-Paper-Conference.pdf)
3. Kording KP, Vogelstein JT, Chaudhari P, Verstynen T (2025). [Toward a science of prospective learning](https://doi.org/10.1016/j.neuron.2025.11.010). *Neuron* 113(24):4103–4106. [PDF](https://neurodata.io/static/docs/papers/kording2025-toward-a-science-of-prospective-learning.pdf)
4. Bai Y, Shuai C, De Silva A, Yu S, Chaudhari P, Vogelstein JT (2026). [Prospective learning in retrospect](https://doi.org/10.1007/978-3-032-00686-8_3). *Lecture Notes in Computer Science*, 17–29. [PDF](https://arxiv.org/pdf/2507.07965)
5. Bai Y, Acharyya A, De Silva A, Shen Z, Hassett J, Vogelstein JT (2026). [Optimal control of the future via prospective learning with control](https://proceedings.mlr.press/v331/bai26a.html). *Learning for Dynamics and Control*, PMLR 331:1157–1180. [PDF](https://raw.githubusercontent.com/mlresearch/v331/main/assets/bai26a/bai26a.pdf)

## People

These people developed the ideas behind prospective learning:

[Ashwin De Silva](https://laknath1996.github.io/), [Yuxin Bai](https://github.com/YuxinB), Cecelia Shuai, Siyu Yu, [Rahul Ramesh](https://rahulramesh.info/), [Rubing Yang](https://scholar.google.com/citations?user=Mo8VdkoAAAAJ), [Aranyak Acharyya](https://aranyak-acharyya.github.io/), Beiya (Alexa) Xu, [Pratik Chaudhari](https://pratikac.github.io/), [Konrad Kording](https://koerding.com/), [Timothy Verstynen](https://www.cognitiveaxon.com/), [Joshua T. Vogelstein](https://neurodata.io/about/jovo/).

## Funding

NSF 2020312, 2031985, 2145164, 2212519, 2229929 and MoDL. ONR N00014-22-1-2255. AWS. MINDS.

```{toctree}
:maxdepth: 1
:hidden:

settings/index
experiments/index
algorithms/index
api
```
