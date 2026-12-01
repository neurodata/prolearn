# Agent instructions

These rules apply to every agent working in this repo, from any lab. Read them before starting a task.

## Design

- The package design and its decisions are kept by the maintainer and are not in this repo.
- Ask the maintainer about every design decision a task needs, in the task's issue. Do not settle a choice yourself, even one with a conventional default.
- Write code only after every question the task needs is answered.
- Before writing an algorithm's code, write its pseudocode for its page in the docs' Algorithms section, and get the maintainer's confirmation.

## Code provenance and licenses

- Code from earlier prospective-learning repos, such as `neurodata/prolearn0` and `YuxinB/ProL`, may be reused where it is good and improved where it is not. Reused code keeps its license and notices: Apache-2.0 for `YuxinB/ProL`.
- Write all other code new. Do not copy, port or adapt code from other projects.
- A dependency, imported by `src/prolearn/` or shipped in its wheel, needs a license compatible with BSD-3-Clause.
- A subprocess baseline needs only a license that permits the use. It is installed separately and never vendored or shipped. A runner script that imports it lives outside the wheel and runs as its own process.

## Workflow

- One task gets one GitHub issue, one branch, one worktree and one pull request.
- Branch from the latest `origin/main`. Do not edit the main checkout.
- Claim a task by assigning its issue before starting. Leave tasks another agent has claimed.
- Keep each pull request to one purpose, and add its user-facing changes to `CHANGELOG.md` under "Unreleased".
- Before asking to merge, update the branch from `main` and rerun the checks.
- Before running code for results, have a model from a different lab review it, and fix what it finds. Results from unreviewed code are not committed or reported.
- A pull request merges after CI passes and a model from a different lab reviews it. The maintainer merges.
- Keep runtime state (run folders, caches, databases) inside your worktree. Run any server on a free port.
- Remove your worktree after its pull request merges or closes.

## Results and figures

- Every result file is JSON with a `resources` block: wall-clock time, FLOPs, peak memory, energy where measured, hardware, library versions, and the git SHA with a flag for uncommitted changes.
- Draw figures from the result files, never from a live run.
- Every results plot shows the Bayes-optimal level and the chance level when they can be computed, and at least one baseline method.
- Color marks the model, such as the MLPs, the trees or the Transformers. Batch and online arms of a model share its color, which is the same in every figure. Arms with time features other than harmonic or none, such as rotary steps, take a lighter shade and a legend column of their own.
- Line style marks the mode: batch dashed, online solid. Markers mark the time features: none with harmonic features, crosses without time, circles for rotary steps, squares for polynomial features.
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
uv run sphinx-build -W --keep-going docs docs/_build/html
```
