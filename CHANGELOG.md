# Changelog

Each pull request adds its user-facing changes under "Unreleased".

## Unreleased

### Added

- `prolearn.resources.ResourceMeter`, which records the time, FLOPs, energy, memory and updates of each call a learner makes, as readings labeled measured, estimated or absent. Its `resources()` block also records the energy source, sampling interval, idle power and any other load on the machine, and the torch ops counted without a FLOP formula.
- `prolearn.results`, which validates result files against a JSON Schema shipped with the package, and saves and loads them.
- `jsonschema` as a dependency, `prolearn[torch]` for torch FLOP counts and device memory, and `prolearn[energy]`, which reads energy counters through Zeus.
- Package skeleton, tooling, CI, Sphinx documentation site with an examples gallery and release workflow.
