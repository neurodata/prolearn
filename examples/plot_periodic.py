"""
Prospective risk on a task that flips
=====================================

Draw the first figure of the ``periodic-poisson`` experiment from its committed
result file. The label is the sign of x, flipped every 10 steps, and each step
holds a Poisson(1) number of samples. The learners ran once, with
``experiments/run_periodic.py``. Here :func:`prolearn.results.read_result`
loads their result file, and ``experiments/draw_periodic.py`` draws the figure
with :func:`prolearn.plotting.plot_risk`, as it does for the experiments page.
This figure therefore changes whenever that page's does.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from prolearn.results import read_result

# The docs build runs this from ``examples/`` with no ``__file__``. Find the
# repo root, which holds the experiment scripts and their result files.
here = Path(__file__).parent if "__file__" in globals() else Path.cwd()
here = here.resolve()
root = next(
    (
        p
        for p in (here, *here.parents)
        if (p / "experiments" / "draw_periodic.py").is_file()
    ),
    None,
)
if root is None:
    raise FileNotFoundError("run this from a checkout of the prolearn repo")
scripts = str(root / "experiments")
sys.path.append(scripts)
try:
    from draw_periodic import figures
finally:
    sys.path.remove(scripts)

name = "periodic-poisson"
result = read_result(root / "docs" / "experiments" / "results" / f"{name}.json")
_, figure, caption = next(figures(name, result))
print(caption)
plt.show()
