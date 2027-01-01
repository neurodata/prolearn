"""
Online learning
===============

Train two online MLPs one step at a time on a short stream from
:func:`prolearn.datasets.make_linear_drift`. Each update takes the step's new
samples and never revisits the past. Pro-OMLP (monomial) reads monomials of
the step on a window that reaches the horizon past the stream. OMLP reads no
time, so it can track the drift but not forecast it. The `Online learning`
page of the experiments runs them on longer streams.
"""

import matplotlib.pyplot as plt

from prolearn import _draw
from prolearn.datasets import make_linear_drift
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.preprocessing import PolynomialTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.weights import UniformWeights

n_steps, horizon = 150, 50
checkpoints = [25, 50, 75, 100, 125, 150]
X, y, t, futures = make_linear_drift(
    n_steps,
    slope=0.4,
    samples_per_step=20,
    checkpoints=checkpoints,
    horizon=horizon,
    n_futures=20,
    random_state=0,
)
learners = {
    "Pro-OMLP (monomial)": PolynomialTimeFeatures(window=(1, n_steps + horizon)),
    "OMLP": None,
}
with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for (name, features), marker in zip(learners.items(), ("", "x"), strict=True):
        # The online solver and rate of the experiments' online MLPs.
        mlp = TorchMLPClassifier(
            solver="adagrad", learning_rate_init=0.1, random_state=0
        )
        records = evaluate_over_time(
            ProspectiveClassifier(mlp, features),
            X,
            y,
            t,
            futures,
            UniformWeights(horizon),
            mode="online",
            buffer_size=1,  # The newest step alone.
        )
        steps = [r["t"] for r in records]
        risks = [r["prospective_risk"] for r in records]
        ax.plot(steps, risks, color="#CC3311", ls="--", lw=2, marker=marker, label=name)
        print(name, [round(r, 2) for r in risks])
    ax.axhline(0.5, color=_draw.MUTED, linestyle=":", lw=1, label="Chance")
    ax.axhline(0.0, color=_draw.INK, linestyle="--", lw=1, label="Bayes-optimal")
    ax.set_xticks([checkpoints[0], n_steps])
    ax.set_yticks([0, 0.5])
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Prospective risk")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=4, frameon=False)
plt.show()
