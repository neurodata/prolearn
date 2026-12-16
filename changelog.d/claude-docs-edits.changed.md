The docs' home page opens with a schematic of an agent that learns, perceives, thinks and decides, modified from Figure 1 of De Silva et al. (2024), and a four-step version of the algorithm. Each arrow in the network schematics is labeled with the value it carries, and the Pro-MLP and DeepAR schematics hold their equations. The size-and-cost figure labels its oblique forest Pro-Oblique Forest.
The algorithm pages and schematics mark which parts of each network perceive, think and decide.
The schematics and their equations share the algorithm's notation: $z$ for the internal representation and $c$ for biases. Each arrow out of a box names its value.
The docs call a learner an agent. Page addresses do not change.
Figure captions carry no numbers.
The settings pages open with a figure and state each symbol's space in the equations, in place of notation tables. Block parity's figure is a pairs plot.
The size and cost figure draws the Transformer in its model's green.
Each box in a schematic holds only the right-hand side of its equation, and a green bracket spans the boxes of each step.
The Pro-MLP, GRU and Transformer pages define each size in one sentence under the equations, in place of a list of symbols.
Each algorithm states its input and output together. Its functions and settings follow the steps, with a table of the batch and online modes.
The pages write each count as a capital that says what it counts, with an upright subscript for which count: $T$ for steps, $N$ for samples and $L$ for layers. The horizon is $T_{\mathrm{h}}$ and the period is $T_{\mathrm{p}}$. The size of a vector is $D$ with the vector as its subscript, such as $D_{x}$.
