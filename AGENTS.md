# Agent instructions

These rules apply to every agent working in this repo, from any lab. Read them before starting a task.

## Design

- The package design and its decisions are kept by the maintainer and are not in this repo.
- Ask the maintainer about every design decision a task needs, in the issue that holds the task. Do not settle a choice yourself, even one with a conventional default.
- Write code only after every question the task needs is answered.
- Before writing an algorithm's code, write its pseudocode for its page in the docs' Algorithms section, and get the maintainer's confirmation.

## Code provenance and licenses

- Code from earlier prospective-learning repos, such as `neurodata/prolearn0` and `YuxinB/ProL`, may be reused where it is good and improved where it is not. Reused code keeps its license and notices: Apache-2.0 for `YuxinB/ProL`.
- Write all other code new. Do not copy, port or adapt code from other projects.
- A dependency, imported by `src/prolearn/` or shipped in its wheel, needs a license compatible with BSD-3-Clause.
- A subprocess baseline needs only a license that permits the use. It is installed separately and never vendored or shipped. A runner script that imports it lives outside the wheel and runs as its own process.

## Workflow

- One experiment gets one GitHub issue, labeled `experiment`. Its body states what the experiment runs, the question it answers, and the figure that shows the answer.
- The experiment's issue tracks its work, and nothing else does. Its task list has three steps, and each names what holds it:
  - **Code:** the code pull request.
  - **Runs:** the commit they ran from, the machine, and the pueue or Slurm job IDs.
  - **Results:** the results pull request.
- A code pull request changes code, tests and docs, and carries no runs. Runs start from its merged commit on `main`.
- A results pull request adds runs to a result file with `add_runs`, and draws its figures and pages. It changes no code under `src/`.
- Label each run's pueue or Slurm job with its experiment's issue, as `q` and the issue number: `pueue add --label q159`.
- When the results pull request merges, the issue's body gets the result and a short conclusion. Then the issue closes.
- A finding that needs checking, such as a result too good to trust, becomes a task on its experiment's list before the page reports it.
- Work outside any experiment, such as tooling, run infrastructure or figure styles, gets its own issue or pull request, which closes when it merges.
- One task gets one branch, one worktree and one pull request. The pull request names its task and refers to the experiment's issue with `Refs #N`. It uses `Refs`, never `Closes`, since the issue closes by hand once its result is written.
- A task gets its own issue only when it needs design questions of its own, such as a new arm on an experiment. Make it a sub-issue of the experiment's issue, with `gh issue create --parent N`.
- Branch from the latest `origin/main`. Do not edit the main checkout.
- Claim a task before starting: assign its sub-issue, or open a draft pull request for it. Leave tasks another agent has claimed.
- An issue waits on the maintainer while a question comment in it has no last line starting with **Answer:**. A later comment that starts with an **Answer** line also answers it. An agent writes an **Answer** line only to record the maintainer's decision.
- An issue is blocked by issue N when its body or a comment says "Blocked by #N". No labels mark either state.
- Keep each pull request to one purpose, and add its user-facing changes to `CHANGELOG.md` under "Unreleased".
- Before asking to merge, update the branch from `main` and rerun the checks.
- Before running code for results, have a model from a different lab review it, and fix what it finds. Results from unreviewed code are not committed or reported.
- A pull request merges after CI passes and a model from a different lab reviews it. The maintainer merges.
- Keep runtime state (run folders, caches, databases) inside your worktree. Run any server on a free port. The exception is the checkpoints of experiment runs: set `$PROLEARN_RUNS` to a folder outside every worktree, so a run outlives its worktree. Without it they go to `checkpoints/` in the worktree, and are lost with it.
- Remove your worktree after its pull request merges or closes.

## Results and figures

- Every result file is JSON with a `resources` block: wall-clock time, FLOPs, peak memory, energy where measured, hardware, library versions, and the git SHA with a flag for uncommitted changes.
- Draw figures from the finished runs in `runs/`, never from a live run. The docs draw only the arms `runs/<setting>/status.toml` marks shown.
- Experiment pages describe the shape of the curves: when an arm leaves chance, how it falls, where it levels off, and how far apart curves sit on a log axis. They quote no result numbers, such as risks, means over seeds or FLOPs ratios, and hold no tables of them. The result files keep the numbers. Numbers that define a setting or a learner stay.
- Every results plot shows the Bayes-optimal level and the chance level when they can be computed, and at least one baseline method.
- Color marks the model, such as the MLPs, the trees or the Transformers. Batch and online arms of a model share its color, which is the same in every figure. Arms with time features other than harmonic or none, such as rotary steps, take a lighter shade and a legend column of their own.
- Line style marks the mode: batch dashed, online solid. Markers do not mark time features. They only tell apart arms that share a color and line style, and carry no other meaning.
- On a plot with one family, that family is red. Across families, the palette in `prolearn.plotting` fixes each family's color.

## Tooling

- Python 3.11–3.14, managed with `uv`. `uv.lock` is committed.
- `hatchling` builds the package. The version is static in `pyproject.toml`.
- `ruff`, with a line length of 88 and the rule set in `pyproject.toml`.
- `pyrefly` for types, at its default levels plus the errors listed in `pyproject.toml`.
- numpydoc docstrings on every public module, class and function.
- `pytest` with `hypothesis`. CI fails a pull request that lowers coverage by more than 1% from `main`.
- pre-commit runs whitespace and YAML checks, `ruff`, `pyrefly` and `codespell`.
- CI runs on Ubuntu.

Run the checks before opening a pull request:

```bash
uv sync
uv run pre-commit run --all-files
uv run pytest --cov
uv run python experiments/draw_periodic.py --all
uv run sphinx-build -W --keep-going docs docs/_build/html
```
