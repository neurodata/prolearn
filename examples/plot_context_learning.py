"""
Prospective context learning
============================

Train RoPE-Transformer, which rotates attention by each token's step, on
a short switching stream from :func:`prolearn.datasets.make_periodic` with
one sample per step, beside Transformer, the same network reading only the
order of its tokens. Each reads its context of recent samples with each query,
as :class:`prolearn.nn.TorchTransformerClassifier` describes. The `Prospective
context learning` page of the experiments runs it on longer streams. The
shaded steps are task B.
"""

import matplotlib.pyplot as plt

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchTransformerClassifier
from prolearn.weights import UniformWeights

n_steps, period, horizon = 200, 10, 50
checkpoints = [0, 100, 200]
X, y, t, futures = make_periodic(
    n_steps,
    period=period,
    checkpoints=checkpoints,
    horizon=horizon,
    n_futures=20,
    random_state=0,
)
learners = {"RoPE-Transformer": "step", "Transformer": "index"}
with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    # Shade the steps of task B.
    for start in range(period, n_steps, 2 * period):
        ax.axvspan(start + 0.5, start + period + 0.5, color=_draw.INK, alpha=0.22, lw=0)
    for (name, positions), marker in zip(learners.items(), ("", "x"), strict=True):
        learner = TorchTransformerClassifier(
            positions=positions,
            weights=UniformWeights(horizon),
            early_stopping=True,
            random_state=0,
        )
        records = evaluate_over_time(
            learner, X, y, t, futures, UniformWeights(horizon), mode="batch"
        )
        steps = [r["t"] for r in records]
        risks = [r["prospective_risk"] for r in records]
        ax.plot(steps, risks, color="#CC3311", ls="-", lw=2, marker=marker, label=name)
        print(name, [round(r, 2) for r in risks])
    ax.axhline(0.5, color=_draw.MUTED, linestyle=":", lw=1, label="Chance")
    ax.axhline(0.0, color=_draw.INK, linestyle="--", lw=1, label="Bayes-optimal")
    ax.set_xticks([0, n_steps])
    ax.set_yticks([0, 0.5])
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Prospective risk")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=4, frameon=False)
plt.show()
