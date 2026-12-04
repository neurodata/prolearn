"""
Size and cost
=============

Meter what Pro-MLP spends to learn a short switching stream from
:func:`prolearn.datasets.make_periodic`. A
:class:`prolearn.resources.ResourceMeter` counts the training FLOPs of every
call, and :func:`prolearn.model_selection.evaluate_over_time` records them at
each checkpoint beside prospective risk. With ``torch_flops=True`` it counts
the torch operations themselves. Each record also gives the network's weight
count, as ``parameters``. The `Size and cost` page of the experiments compares these
readings across learners.
"""

import matplotlib.pyplot as plt

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter
from prolearn.weights import UniformWeights

n_steps, horizon = 200, 50
checkpoints = [0, 50, 100, 150, 200]
X, y, t, futures = make_periodic(
    n_steps,
    period=10,
    checkpoints=checkpoints,
    horizon=horizon,
    n_futures=20,
    random_state=0,
)
learner = ProspectiveClassifier(
    TorchMLPClassifier(
        learning_rate_init=0.3, early_stopping="prospective", random_state=0
    ),
    SinusoidalTimeFeatures(),
)
records = evaluate_over_time(
    learner,
    X,
    y,
    t,
    futures,
    UniformWeights(horizon),
    mode="batch",
    meter=ResourceMeter(torch_flops=True),
)
print("weights", [r.get("parameters") for r in records][-1])
flops = [r["train_flops"]["value"] for r in records]
risks = [r["prospective_risk"] for r in records]
print("training FLOPs", flops)
with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    # Checkpoint 0 trains on nothing, so it has no place on a log axis.
    ax.plot(flops[1:], risks[1:], color="#CC3311", ls="--", lw=2, label="Pro-MLP")
    ax.set_xscale("log")
    ax.axhline(0.5, color=_draw.MUTED, linestyle=":", lw=1, label="Chance")
    ax.axhline(0.0, color=_draw.INK, linestyle="--", lw=1, label="Bayes-optimal")
    ax.set_yticks([0, 0.5])
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Cumulative training FLOPs, log scale")
    ax.set_ylabel("Prospective risk")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=3, frameon=False)
plt.show()
