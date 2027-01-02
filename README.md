# prolearn

[![CI](https://github.com/neurodata/prolearn/actions/workflows/ci.yml/badge.svg)](https://github.com/neurodata/prolearn/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/neurodata/prolearn/graph/badge.svg)](https://codecov.io/gh/neurodata/prolearn)
[![Docs](https://github.com/neurodata/prolearn/actions/workflows/docs.yml/badge.svg)](https://docs.neurodata.io/prolearn/)
[![PyPI](https://img.shields.io/pypi/v/prolearn)](https://pypi.org/project/prolearn/)
[![Python](https://img.shields.io/pypi/pyversions/prolearn)](https://pypi.org/project/prolearn/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

`prolearn` is a Python package for prospective learning: supervised learning for a process that changes over time, scored on its future. It is in early development, so its API may change.

## Docs

The [docs](https://docs.neurodata.io/prolearn/) have four parts:

- [Settings](https://docs.neurodata.io/prolearn/settings/): the tasks, and how agents are scored on them.
- [Experiments](https://docs.neurodata.io/prolearn/experiments/): one claim per page, with its figure and the command that reproduces it.
- [Algorithms](https://docs.neurodata.io/prolearn/algorithms/): each agent's pseudocode, and each network's figure and equations.
- [API reference](https://docs.neurodata.io/prolearn/api.html): the classes and functions, with examples.

## Install

The agents are newer than the release on PyPI, so install from GitHub. The `torch` extra adds the networks:

```bash
pip install "prolearn[torch] @ git+https://github.com/neurodata/prolearn"
```

For development, clone the repo and run `uv sync`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Papers

The [docs](https://docs.neurodata.io/prolearn/) list the papers on prospective learning.

## Earlier code

- [neurodata/prolearn0](https://github.com/neurodata/prolearn0): the code for the NeurIPS 2024 paper "Prospective Learning: Learning for a Dynamic Future"
- [neurodata/prolearn2](https://github.com/neurodata/prolearn2)
- [neurodata/procontrol](https://github.com/neurodata/procontrol)
- [neurodata/ProspectiveLearningwithControl](https://github.com/neurodata/ProspectiveLearningwithControl)
- [neurodata/ProspectiveForaging](https://github.com/neurodata/ProspectiveForaging)
- [YuxinB/ProL](https://github.com/YuxinB/ProL)
- [YuxinB/PLuC](https://github.com/YuxinB/PLuC): prospective learning with control, on the foraging task

## License

BSD-3-Clause. See [LICENSE](LICENSE).
