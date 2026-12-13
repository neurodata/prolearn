# Reading the figures

- Curves show the median over seeds, and bands show the interquartile range. Neither is smoothed.
- Color marks the model, as {data}`prolearn.plotting.FAMILY_COLORS` fixes it:
  - Blue: MLPs
  - Olive: boosted trees
  - Red: oblique and online trees
  - Green: Transformers
  - Orange: GRUs
  - Purple: DeepAR
  - Yellow: Chronos-2
- Each figure draws only the arms its point needs.
- Line style marks the one contrast a figure draws, and its legend names the arms:
  - Solid: the first, such as the arm with time, Fourier features or batch
  - Dashed: the second, such as the arm without time, monomials or online
- Line width marks size, where a figure contrasts it:
  - Thick: full size
  - Thin: small
- Markers only tell apart arms that share a color, line style and width.
- The risk axes stop a little above chance, and bands above that are cut off.
