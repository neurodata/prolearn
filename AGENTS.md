# Agent instructions

These rules apply to every agent working in this repo, from any lab. Read them before starting a task.

## Design

- Design questions and their answers live in this repo's issues. A rule that outlives its task goes into this file or the docs.
- Where scikit-learn has a convention for a choice, follow it without asking, and say so in the issue. Examples are argument names, return shapes, and how a generator returns extra outputs. Where PyTorch's convention for the same choice differs, ask.
- Ask the maintainer about every other design decision a task needs, in the issue that holds the task. Do not settle a choice yourself, even one with a conventional default.
- Three kinds of choice are the agent's to make without asking. Choose names for functions, files, arms and slugs. Reuse the hyperparameters the repo already uses for existing settings. Choose figure details within the rules under Results and figures. List these choices in the issue as decided, so the maintainer can object.
- Write code only after every question the task needs is answered.
- Every deep network built on torch takes a `device`, with the default `"auto"`: CUDA, then MPS, then the CPU. Tests pass `device="cpu"` for exact results.
- State each setting's value once. Where two options must agree, such as a fixed epoch count and a patience as long, name the value and use the name for both.
- Before writing an algorithm's code, write its pseudocode for its page in the docs' Algorithms section, and get the maintainer's confirmation.
- Tag each implemented step with its pseudocode step id, write a property test per step, and give the second-lab reviewer the pseudocode page.

## Code provenance and licenses

- Code from earlier prospective-learning repos, such as `neurodata/prolearn0`, `YuxinB/ProL`, `neurodata/treeple` and `neurodata/SDTF`, may be reused where it is good and improved where it is not. Reused code keeps its license and notices: Apache-2.0 for `YuxinB/ProL`.
- Write all other code new. Do not copy, port or adapt code from other projects.
- A dependency, imported by `src/prolearn/` or shipped in its wheel, needs a license compatible with BSD-3-Clause.
- A subprocess baseline needs only a license that permits the use. It is installed separately and never vendored or shipped. A runner script that imports it lives outside the wheel and runs as its own process.

## Running experiments

- Run arms only through `runboard launch`, with neurodata/prolearn-dev's `experiments/launch.py`: `uv run --no-project ~/github/prolearn-dev/experiments/launch.py SETTING ARM... --seeds 0-4 --host skipjack`. It runs a snapshot of the checkout's working tree. No commit, review, issue or pull request is needed before a run.
- Run on Skipjack by default. Run on the Mac, `--host mac`, only when the maintainer says to run locally. Skipjack's login needs the maintainer's MFA, and its shared socket often drops: check `ssh -O check skipjack` before each Skipjack step. If it is down, ask the maintainer to log in. Do not fall back to the Mac.
- Each arm gets five seeds, `--seeds 0-4`, and counts as complete only when all five finish.
- Launch arms with deep networks, such as MLPs, Transformers, GRUs and language models, with `--gpu`. Run them on a CPU only to debug, or when the maintainer asks.
- After a Skipjack sweep, check `sacct` before assuming its runs finished.
- Each run writes its folder on the host, under `$RUNBOARD_RUNS/prolearn/folders/<snapshot>/<setting>/<arm>/seed<N>/`, with its checkpoints, so a stopped run resumes when the same snapshot runs it again.
- `runboard keep` copies runs into neurodata/prolearn-dev's `runs/<snapshot>/`. Runs from any code may be kept there.
- A figure draws only runs whose prolearn code tree is the tree of a commit on `main`. `runboard publish` copies kept runs into `results/` and refuses any other run. A publish lands through a pull request.
- `experiments/arms.py` defines every arm and each setting's arms, as plain literals that import only the standard library. `run_settings.py` builds its settings from it, and the maintainer's run tools load it by its path. Keep the path, and keep its imports to the standard library.
- Every arm published under `results/<setting>/` is shown, and the next docs build draws it. Publishing an arm, or removing its folder, goes through a pull request. The site builds only when the maintainer asks, with `gh workflow run docs.yml`. Publish an arm only when every seed has finished.
- Check a finding that looks too good to trust before showing its arm.
- When an arm's seeds finish, show the maintainer its setting's page on the runboard dashboard, which plots every arm against t and against FLOPs.
- An arm's code merges into `main` through a pull request whenever it is ready. No run waits on it. A change to what a page says is a pull request too.
- When the maintainer asks to prototype, launch from the working tree with `--last-only`, which scores each run at t = T alone. Drop `--last-only` only when the maintainer asks for every checkpoint.
- When a prototype sweep finishes, draw its heat map with `uv run --extra plot python experiments/scratch_heat.py SETTING ROOT... --out STEM`, and show the maintainer the figure. Each `ROOT` holds a snapshot's run folders, such as a copy of `$RUNBOARD_RUNS/prolearn/folders/<snapshot>`. Put `STEM` in your scratch space.
- A prototype's runs never back a figure, page or claim. To keep a result, merge its code through a pull request, and launch the arm again from `main`.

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
- A light pull request changes only paths that `.github/light-paths` lists, such as `docs/` and `changelog.d/`. It needs no second-lab review. Its author turns on auto-merge with `gh pr merge --auto --merge`, and it merges once CI passes.
- Keep runtime state (caches, databases) inside your worktree. Run any server on a free port.
- Remove your worktree after its pull request merges or closes.

## Results and figures

- Every run's `config.json` has a `resources` block: wall-clock time, FLOPs, peak memory, energy where measured, hardware, library versions, and the git SHA with a flag for uncommitted changes.
- Each experiment page makes one claim. Each figure makes one point that no other figure on its page makes. Draw no panel that repeats another. `PAGES` in `experiments/draw_pages.py` maps each page to its figures and each figure to its settings and arms. The page's figures, its captions' seed counts and its `run_settings.py` commands all come from that map, so a page never lists an arm it does not draw.
- Draw figures from the finished runs in `results/`, never from a live run. The docs draw every arm published there.
- Experiment pages describe the shape of the curves: when an arm leaves chance, how it falls, where it levels off, and how far apart curves sit on a log axis. They quote no result numbers, such as risks, means over seeds or FLOPs ratios, and hold no tables of them. `results/` keeps the numbers. Numbers that define a setting or a learner stay.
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
- Code and docs never block each other, and code never waits on runs. The required check, `ci-ok`, waits on neither the `plotting` job, which runs every test that draws, nor the `docs` job. A pull request that changes `results/` must pass the `results` job, which `ci-ok` waits on: every arm it changes and keeps has every seed in `SEEDS`, finished, with each run's tree on the target branch, and valid. Removing a whole arm passes. A code-only pull request skips it. Published folders hold no `failed.json`, so a run that failed before it was published is refused by `runboard publish`, not here. A test that reads the committed runs is marked `runs_data`, which `tests/conftest.py` does for any test that calls `committed()`, `shown_runs(ROOT, …)` or `read_runs(ROOT, …)`, and only the Runs data workflow runs it, along with the figure tests. The docs deploy even when a figure fails to draw. A failure of Runs data on `main`, or of the docs' draw, opens or rewrites one issue, and a pass closes it.

A light pull request runs `uv run pre-commit run --from-ref origin/main --to-ref HEAD`, and the Sphinx build if it changes `docs/`. Run the full checks before opening any other pull request:

```bash
uv sync --compile-bytecode
uv run pre-commit run --all-files
uv run pytest --testmon
uv run python experiments/draw_pages.py
uv run sphinx-build -W --keep-going docs docs/_build/html
```
