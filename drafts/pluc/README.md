# Draft: prospective learning with control

An unfinished agent for the foraging task of [issue 392](https://github.com/neurodata/prolearn/issues/392), which holds the design decisions and the confirmed pseudocode. It is not ready for `main`: it has no tests, no docs and no published runs.

- `controller.py`: `ProspectiveController`, steps 2 to 5 of the pseudocode. It has the `fit` and `policy` that `prolearn.control.control_over_time` needs.
- `map_test.py`: does it fail because it must learn where its moves lead?
- `one_action_test.py`: can an agent plan from its next action alone?

## Where it stands

It does worse than random moves, whose regret is 2.04. Mean prospective regret over 9 starts, after fitting on random steps, one seed each:

| Agent | 400 steps | 1000 steps |
| --- | --- | --- |
| As drafted, with time | 2.14 | 2.16 |
| As drafted, without time | 1.75 | 1.56 |
| Given the true map, with time | 0.97 | 0.09 |
| Given the true map, without time | 1.16 | 1.16 |

The best policy that sees only the position has regret 1.16. So the likely cause is that the draft must learn where each action sequence leads. The paper's code gives its planner the true map from position and action to next position.

Planning from the next action alone, with random moves after it, has regret 0.00 at a horizon of 5 when the values are exact. Learned by the MLP, it has 1.68 after 1000 steps, and no better after 3000.

## The open question

Question 4 of the issue decided on no map, given or learned. These results put that in doubt. Two ways on, for the maintainer to choose:

1. Learn the one-step move from the agent's own data, and plan through it. Moves are deterministic and there are 21 pairs of cell and action, so 200 random steps should cover most of them. Untested.
2. Give the planner the true map, as the paper's code does.

Either one changes the pseudocode, which needs confirming again before more code is written.

The main score is now prospective loss, by the revised answer to question 7. These tests print regret, since foraging's best policy is known.
