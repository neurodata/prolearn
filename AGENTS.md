# Agent instructions

These rules apply to every agent working in this repo, from any lab. Read them before starting a task.

## Design

- Design questions and their answers live in this repo's issues. A rule that outlives its task goes into this file or the docs.
- Where scikit-learn has a convention for a choice, follow it without asking, and say so in the issue. Examples are argument names, return shapes, and how a generator returns extra outputs. Where PyTorch's convention for the same choice differs, ask.
- Ask the maintainer about every other design decision a task needs, in the issue that holds the task. Do not settle a choice yourself, even one with a conventional default.
- Three kinds of choice are the agent's to make without asking. Choose names for functions, files, arms and slugs. Reuse the hyperparameters the repo already uses for existing settings. Choose figure details within the rules under Results and figures. List these choices in the issue as decided, so the maintainer can object.
- Write code only after every question the task needs is answered.
- Before writing an algorithm's code, write its pseudocode for its page in the docs' Algorithms section, and get the maintainer's confirmation.
- Tag each implemented step with its pseudocode step id, write a property test per step, and give the second-lab reviewer the pseudocode page.

## Code provenance and licenses

- Code from earlier prospective-learning repos, such as `neurodata/prolearn0`, `YuxinB/ProL`, `neurodata/treeple` and `neurodata/SDTF`, may be reused where it is good and improved where it is not. Reused code keeps its license and notices: Apache-2.0 for `YuxinB/ProL`.
- Write all other code new. Do not copy, port or adapt code from other projects.
- A dependency, imported by `src/prolearn/` or shipped in its wheel, needs a license compatible with BSD-3-Clause.
- A subprocess baseline needs only a license that permits the use. It is installed separately and never vendored or shipped. A runner script that imports it lives outside the wheel and runs as its own process.

## Running experiments

- Run arms only with `experiments/run.py`: `uv run python experiments/run.py SETTING ARM... --seeds 0-4 --skipjack`. With `--skipjack` it submits a Slurm array on Skipjack. Without it, it queues pueue jobs on the Mac. No issue or pull request is needed before a run.
- Run on Skipjack by default. Run on the Mac only when the maintainer says to run locally. Skipjack's login needs the maintainer's MFA, and its shared socket often drops: check `ssh -O check skipjack` before each Skipjack step. If it is down, ask the maintainer to log in. Do not fall back to the Mac.
- Each arm gets five seeds, `--seeds 0-4`, and counts as complete only when all five finish.
- After a Skipjack sweep, check `sacct` before assuming its runs landed.
- `run.py` runs a commit, never a working tree, and refuses files changed since it. A commit off `main` is pushed, tagged `run/<sha>`, and reviewed by a model from another lab with `commit-review`. Its jobs run only if the review passes. A commit on `main` was reviewed with its pull request.
- Each checkpoint lands in `runs/<setting>/<arm>/seed<N>/` on `main` within seconds. Each machine's pusher commits it with a deploy key, with no pull request. Only the run scripts and `run.py` write `runs/`.
- `run.py SETTING ARM --show` marks an arm shown, and the next docs build draws it. The site builds only when the maintainer asks, with `gh workflow run docs.yml`. `--show` refuses an arm with a seed unfinished, run on code not committed, or run from a commit with no passed review. `run.py SETTING ARM --drop "reason"` marks an arm dropped. An arm marked neither is undecided. The docs never show a dropped arm.
- `experiments/plan.toml` names the arms each setting should run. Plan an arm by editing it in a pull request. `experiments/board.py` writes the board of where each planned arm stands, from the plan, `runs/` and pueue.
- Check a finding that looks too good to trust before showing its arm.
- When an arm's seeds finish, draw its setting from the results clone, with `uv run --extra plot python experiments/draw_settings.py SETTING --runs ~/github/prolearn-results --unfinished --out DIR` and `DIR` in your scratch space, and show the maintainer the figure.
- An arm's code merges into `main` through a pull request whenever it is ready. No run waits on it. A change to what a page says is a pull request too.
- Checkpoints go to `$PROLEARN_RUNS`, outside every worktree, so a stopped run resumes after its worktree is removed.
- When the maintainer asks to prototype, run `run.py SETTING ARM... --scratch TOPIC`, with `--skipjack` or on the Mac as the maintainer says. It runs a snapshot of the working tree, with no commit on the branch, no review, no issue and no pull request. It writes under `$PROLEARN_SCRATCH/<topic>` on the Mac and `$PROLEARN_SCRATCH_EXPORT/<topic>` on Skipjack, never in `runs/`. The board shows scratch runs in their own block.
- A scratch run is scored at t = T alone. Add `--curve` only when the maintainer asks for every checkpoint.
- When a scratch sweep finishes, draw its heat map with the command the launch printed, `uv run --extra plot python experiments/scratch_heat.py TOPIC SETTING`, and show the maintainer the figure.
- Scratch runs never back a figure, page or claim. To keep a result, merge its code through a pull request, and run the arm again without `--scratch`.

## Workflow

- A task that needs design questions gets a GitHub issue, which holds the questions and their answers. Make a task that belongs to another issue its sub-issue, with `gh issue create --parent N`.
- One task gets one branch, one worktree and one pull request. The pull request names its task and refers to its issue, if it has one, with `Refs #N`.
- Branch from the latest `origin/main`. Do not edit the main checkout.
- Claim a task before starting: assign its issue, or open a draft pull request for it. Leave tasks another agent has claimed.
- An issue waits on the maintainer while a question comment in it has no last line starting with **Answer:**. A later comment that starts with an **Answer** line also answers it. An agent writes an **Answer** line only to record the maintainer's decision.
- Number questions in sequence across an issue's comments. Give each a bold short title, the facts the choice turns on, a **Proposed:** default, and the alternative if there is one. When the maintainer answers, anywhere and however tersely, edit the question's comment to add `**Answer:** <the decision in full words>. Maintainer, <date>.` as the last line under that question. neurodata/prolearn#183 shows the shape.
- An issue is blocked by issue N when its body or a comment says "Blocked by #N". No labels mark either state.
- Keep each pull request to one purpose. Add its user-facing changes as files in `changelog.d/`, named as `changelog.d/README.md` says, and leave `CHANGELOG.md` alone.
- Before asking to merge, rerun the checks. The pushers move `main` every few minutes, so a branch need not be up to date with it to merge.
- A pull request merges after CI passes and a model from a different lab reviews it. The maintainer merges.
- A light pull request changes only paths that `.github/light-paths` lists, such as `docs/`, `changelog.d/` and `experiments/plan.toml`. It needs no second-lab review. Its author turns on auto-merge with `gh pr merge --auto --merge`, and it merges once CI passes. Planning an arm is a light pull request.
- Keep runtime state (caches, databases) inside your worktree. Run any server on a free port.
- Remove your worktree after its pull request merges or closes.

## Results and figures

- Every run's `run.json` has a `resources` block: wall-clock time, FLOPs, peak memory, energy where measured, hardware, library versions, and the git SHA with a flag for uncommitted changes.
- Each experiment page makes one claim. Each figure makes one point that no other figure on its page makes. Draw no panel that repeats another. `PAGES` in `experiments/draw_pages.py` maps each page to its figures and each figure to its settings and arms. The page's figures, its captions' seed counts and its `run.py` commands all come from that map, so a page never lists an arm it does not draw.
- Draw figures from the finished runs in `runs/`, never from a live run. The docs draw only the arms `runs/<setting>/status.toml` marks shown.
- Experiment pages describe the shape of the curves: when an arm leaves chance, how it falls, where it levels off, and how far apart curves sit on a log axis. They quote no result numbers, such as risks, means over seeds or FLOPs ratios, and hold no tables of them. `runs/` keeps the numbers. Numbers that define a setting or a learner stay.
- Every results plot shows the Bayes-optimal level and the chance level when they can be computed, and at least one baseline method.
- Each figure draws the fewest arms that make its point. The Generality table holds the rest.
- Color marks the model, such as the MLPs, the trees or the Transformers, the same in every figure and in every mode, with no shades.
- Line style marks the one contrast a figure draws, such as time against no time, Fourier against monomial, or batch against online: the second of the two is dashed. The caption or legend names it.
- Line width marks size, where a figure contrasts it: thick for full size, thin for small.
- Markers only tell apart arms that share a color, line style and width, and carry no other meaning.
- Call the numbers a model learns its parameters, in prose, labels and captions. Do not call them weights or learned numbers.
- The palette in `prolearn.plotting` fixes each family's color, the same in every figure, whether it holds one family or several.

## Tooling

- Python 3.11–3.14, managed with `uv`. `uv.lock` is committed.
- `hatchling` builds the package. The version is static in `pyproject.toml`.
- `ruff`, with a line length of 88 and the rule set in `pyproject.toml`.
- `pyrefly` for types, at its default levels plus the errors listed in `pyproject.toml`.
- numpydoc docstrings on every public module, class and function.
- `pytest` with `hypothesis`. CI fails a pull request that lowers coverage by more than 1% from `main`.
- Unit tests check code logic on tiny fixtures, such as a few checkpoints or a few training rounds, not how well a model learns.
- Mark a test `slow` if it takes 0.2 s or more, or if it trains a model to check what it learns. Plain `pytest` leaves slow tests out. CI runs every test with `--runslow`, except on a light pull request, which runs only the tests that read prose or the plan.
- `pytest --testmon` runs only the tests that the changed Python code reaches. It does not see changes to other files, such as `result.schema.json`. After changing one, run `pytest --runslow`.
- pre-commit runs whitespace and YAML checks, `ruff`, `pyrefly` and `codespell`.
- CI runs on Ubuntu.
- Code, runs and docs never block each other. The required check, `ci-ok`, waits on neither the `plotting` job, which runs every test that draws, nor the `docs` job. A test that reads the committed runs is marked `runs_data`, which `tests/conftest.py` does for any test that calls `committed()`, `shown_runs(ROOT, …)` or `read_runs(ROOT, …)`, and only the Runs data workflow runs it, along with the figure tests. The docs deploy even when a figure fails to draw. A failure of Runs data on `main`, or of the docs' draw, opens or rewrites one issue, and a pass closes it.

A light pull request runs `uv run pre-commit run --from-ref origin/main --to-ref HEAD`, and the Sphinx build if it changes `docs/`. Run the full checks before opening any other pull request:

```bash
uv sync --compile-bytecode
uv run pre-commit run --all-files
uv run pytest --testmon
uv run python experiments/draw_pages.py
uv run sphinx-build -W --keep-going docs docs/_build/html
```
