# Changelog

Each pull request adds its user-facing changes under "Unreleased".

## Unreleased

### Added

- `prolearn.resources.ResourceMeter`, which records the time, FLOPs, energy, memory and updates of each call a learner makes, as readings labeled measured, estimated or absent.
- `prolearn.results`, which validates result files against a JSON Schema shipped with the package, and saves and loads them.
- `jsonschema` as a dependency, and `prolearn[torch]` for torch FLOP counts and device memory.
- Package skeleton, tooling, CI, Sphinx documentation site with an examples gallery and release workflow.
