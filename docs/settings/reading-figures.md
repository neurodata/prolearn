# Reading the figures

**Risk over time**

- Curves show the median over seeds, and bands show the interquartile range. Neither is smoothed.
- Color marks the model, as {data}`prolearn.plotting.FAMILY_COLORS` fixes it:
  - Blue: MLPs
  - Olive: forests
  - Red: oblique forests
  - Green: Transformers
  - Orange: GRUs
  - Purple: DeepAR
  - Yellow: Chronos-2
- A dashed curve is an agent that does not read time. The other curves are solid.
- Line width marks size only where a figure draws one model at two sizes. The thin curve is the smaller one.
- Markers only tell apart arms that share a color, line style and width.
- Gray and white lines are references:
  - Dotted: chance
  - Dashed: the Bayes risk
  - Dash-dotted: a rule that does not track time, which the legend names
- The risk axes stop a little above chance, and bands above that are cut off.

**The stream above the curves**

- Each circle is one sample, filled for label 1 and hollow for label 0.
- Shading marks the steps of one task, so its edges show when the task switches. Drift has no tasks, so it has no shading.

**Training cost**

- The horizontal axis is the FLOPs spent in training, and the vertical axis is late risk.
- Each marker is one seed, in its model's color. Forests are stars.
- A marker's area grows with the model's size.
- Both axes are on log scales.
