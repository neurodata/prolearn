Figures, pages and arm names say Transformer in place of TF, so Pro-TF is now Pro-Transformer and OTF is OTransformer. The algorithm page moves from `algorithms/tf` to `algorithms/transformer`. Recorded runs keep the name they ran under.
Every symbol on the algorithm and setting pages carries its space, and the Transformer's pseudocode and schematic use queries, keys and values.
The size-and-cost page draws the Transformer in place of two Pro-Transformer arms. It adds GRU and the small DeepAR, and draws Pro-Oblique Forest (tuned) once its runs are published.
The notation page is gone. Each page defines its symbols where it first uses them.
Each algorithm page opens with its architecture: the schematic, its symbols, then the predictive distribution as equations. Standard parts, such as an LSTM layer, are one box each. The long code notes are cut to links.
The algorithm steps are perceive, update beliefs, decide and learn. Decide was predict, and update beliefs was infer. `ResourceMeter.measure` takes `"decide"` in place of `"predict"`. The `predict` methods keep their name.
The tuning page is gone. The algorithms page gives the settings the figures use.
The GRU's schematic is narrower, with larger labels and one box per step. The Transformer's is two figures, the network and its attention block. The GRU's is two, the network and one layer of its GRU. DeepAR, Chronos-2, Qwen and Gemma are redrawn at the same scale, and Qwen and Gemma share one figure of the prompt. Schematics write concat where they drew a double bar.
