# Baselines that run in their own environment

Each folder here is a `uv` project with its own pinned lock file, outside the
package and its wheel. `prolearn.baselines.WorkerClassifier` starts one as a
worker and talks to it over a pipe.

- `worker/` is the worker's side of the protocol. It needs only NumPy, and
  each baseline's project depends on it by path, as an editable install,
  so every worker runs the one copy here.
- Each baseline's folder holds a `pyproject.toml`, a `uv.lock` and a
  `worker.py` that builds its model from the JSON object on its command line
  and passes it to `prolearn_worker.serve`.

- `chronos2/` runs Chronos-2 through `prolearn_worker.forecast`, the part
  every forecaster shares.
- `deepar/` runs DeepAR from `neuralforecast` through the same part, and
  trains it on the history at each fit.
- `astra/` runs GPT-6.2 Astra, labeling each future in context, through
  OpenAI's API.
- `qwen/` runs Qwen3.5-0.8B with Astra's prompt and rules, on a vLLM server
  it starts on a Linux GPU. Its worker imports `astra/astra_model.py`.
- `gemma/` runs Gemma 4 E2B as `qwen/` runs Qwen, on the same vLLM server
  code. Its worker imports `qwen/qwen_model.py` and `astra/astra_model.py`.

- `dqn/` runs Stable-Baselines3's DQN on the foraging task. It is not a worker,
  since DQN acts as it learns. `train.py` runs one seed in its own process, with
  no time input, and writes its result as JSON. Its tests, in `test_train.py`,
  need its environment, so CI does not run them.

The worker starts with `uv run --project baselines/<name> --locked`, so it
runs in the pinned environment. `tests/worker/` holds a minimal worker that
the tests use.
