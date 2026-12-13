"""
Prospective learning works, no time fails
=========================================

Train Pro-MLP, an MLP that reads Fourier features of the step, and MLP, the
same network without time, on a short switching stream from
:func:`prolearn.datasets.make_periodic`. Each refits on every sample at each
checkpoint, as the batch arms of the experiments do, and
:func:`prolearn.model_selection.evaluate_over_time` scores its prospective
risk. Both take the recipe of the `Prospective learning works` page. Pro-MLP
stops early on the latest steps, and MLP on steps drawn at random. The
shaded steps are task B.
"""

import matplotlib.pyplot as plt
from scipy import stats

from prolearn import _draw
from prolearn.datasets import make_periodic
from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.plotting import FAMILY_COLORS
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.weights import UniformWeights

n_steps, period, horizon = 200, 10, 40
checkpoints = [0, 50, 100, 150, 200]
X, y, t, futures = make_periodic(
    n_steps,
    period=period,
    samples_per_step=stats.poisson(1),
    checkpoints=checkpoints,
    horizon=horizon,
    n_futures=20,
    random_state=0,
)
recipe = {
    "solver": "adagrad",
    "learning_rate_init": 0.3,
    "weight_decay": 0.03,
    "hidden_layer_sizes": (52,),
    "n_iter_no_change": 10,
    "min_iter": 5,
}
# Name, time features, early stopping, and line style: time against no time
# is the figure's one contrast, so the arm without time is dashed.
learners = (
    ("Pro-MLP", SinusoidalTimeFeatures(), "prospective", "-"),
    ("MLP", None, "classical", "--"),
)
with _draw.style():
    figure, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    # Shade the steps of task B.
    for start in range(period, n_steps, 2 * period):
        ax.axvspan(start + 0.5, start + period + 0.5, color=_draw.INK, alpha=0.22, lw=0)
    for name, features, stopping, style in learners:
        model = TorchMLPClassifier(**recipe, early_stopping=stopping, random_state=0)
        records = evaluate_over_time(
            ProspectiveClassifier(model, features),
            X,
            y,
            t,
            futures,
            UniformWeights(horizon),
            mode="batch",
        )
        steps = [r["t"] for r in records]
        risks = [r["prospective_risk"] for r in records]
        ax.plot(
            steps, risks, color=FAMILY_COLORS["batch MLP"], ls=style, lw=2, label=name
        )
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
