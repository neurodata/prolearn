"""
Prospective learning works, no time fails
=========================================

Train Pro-Forest, boosted trees that read Fourier features of the step, and
Forest, the same trees without time, on a short switching stream from
:func:`prolearn.datasets.make_periodic`. Each refits on every sample at each
checkpoint, as the batch arms of the experiments do, and
:func:`prolearn.model_selection.evaluate_over_time` scores its prospective
risk. The `Prospective learning works` page of the experiments runs the same
learners on longer streams.
"""

import matplotlib.pyplot as plt

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.ensemble import HistGradientBoostingClassifier
from prolearn.model_selection import evaluate_over_time
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.weights import UniformWeights

n_steps, horizon = 200, 40
checkpoints = [0, 50, 100, 150, 200]
X, y, t, futures = make_periodic(
    n_steps,
    period=10,
    checkpoints=checkpoints,
    horizon=horizon,
    n_futures=20,
    random_state=0,
)
learners = {
    "Pro-Forest": SinusoidalTimeFeatures(),
    "Forest": None,
}
with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    # Both are batch learners of one model, so both are red and dashed, and a
    # marker tells them apart.
    for (name, features), marker in zip(learners.items(), ("", "x"), strict=True):
        learner = ProspectiveClassifier(
            HistGradientBoostingClassifier(random_state=0), features
        )
        records = evaluate_over_time(
            learner, X, y, t, futures, UniformWeights(horizon), mode="batch"
        )
        steps = [r["t"] for r in records]
        risks = [r["prospective_risk"] for r in records]
        ax.plot(steps, risks, color="#CC3311", ls="--", lw=2, marker=marker, label=name)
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
