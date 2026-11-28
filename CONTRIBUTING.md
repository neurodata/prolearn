# Contributing

Pull requests are welcome from anyone. The maintainer reviews and merges them.

## Before you start

Open an issue, or comment on an existing one, describing what you plan to change. The maintainer may decline a change that does not fit the package's direction.

## Set up

```bash
git clone https://github.com/neurodata/prolearn.git
cd prolearn
uv sync
uv run pre-commit install
```

## Make a change

- Branch from the latest `main`. Keep each pull request to one purpose.
- Write numpydoc docstrings on every public module, class and function.
- Add tests. CI fails a pull request that lowers coverage by more than 1% from `main`.
- Add your user-facing changes to `CHANGELOG.md` under "Unreleased".

Run the checks before opening a pull request:

```bash
uv run pre-commit run --all-files
uv run pytest --cov
uv run sphinx-build -W --keep-going docs docs/_build/html
```

Agents follow the rules in [AGENTS.md](AGENTS.md).

## Copyright

Contributions are licensed under BSD-3-Clause, the license in [LICENSE](LICENSE). Copyright is held by the prolearn developers: the commit authors and co-authors in the git history, which governs. To list them, run in a clone:

```bash
git log --format='%aN <%aE>%n%(trailers:key=Co-authored-by,valueonly)' | sort -u
```

GitHub's [contributors page](https://github.com/neurodata/prolearn/graphs/contributors) is a convenience and may be incomplete. AI co-authors, such as `noreply@anthropic.com`, are credited in commits but are not copyright holders.
