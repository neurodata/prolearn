# runs

Every run of the experiments, one folder per seed: `<setting>/<arm>/seed<N>/`.

- `run.json` holds the setting, the reference levels, the resources and the run's entry. `run.checkpoints` lists every checkpoint the run will reach.
- `step-<t>.json` holds the record of checkpoint `t`.
- `failed.json` marks a run that raised.
- `<setting>/status.toml` marks each arm shown, which the docs draw, or dropped with a reason.
- `_reviews/<sha>.md` holds the review of a commit that ran before it reached `main`.

The jobs write these files, and a pusher on each machine commits them to `main` about once a minute. `experiments/run.py` starts the jobs. `experiments/run_files.py` reads and writes the files.
