# Changelog

Each pull request adds its user-facing changes under "Unreleased".

## Unreleased

### Changed

- A result file holds every run on one setting, all arms and seeds, from one runner call at one commit: `schema_version` 2, with `setting`, `reference`, `resources` and a `runs` list. `prolearn.plotting.plot_risk` and `plot_paired_differences` take that one file. Files store no summaries over seeds.
- `AGENTS.md` allows reusing code from earlier prospective-learning repos.

### Added

- `prolearn.plotting`, which draws risk over time, prospective risk against cumulative training FLOPs or joules, and paired per-seed differences from result files. It fixes one color per method family, marks time features by line style, draws chance and Bayes-optimal levels, and saves SVG. `prolearn[plot]` installs matplotlib for it.

## 0.1.0.dev0 (2026-11-29)

### Added

- `prolearn.resources.ResourceMeter`, which records the time, FLOPs, energy, memory and updates of each call a learner makes, as readings labeled measured, estimated or absent. Its `resources()` block also records the energy source, idle power and any other load on the machine.
- `prolearn.results`, which validates result files against a JSON Schema shipped with the package, and saves and loads them.
- `jsonschema` as a dependency, `prolearn[torch]` for torch FLOP counts and device memory, and `prolearn[energy]`, which reads energy counters through Zeus.
- Package skeleton, tooling, CI, Sphinx documentation site with an examples gallery and release workflow.
