"""Run the MLPs with time on periodic-poisson under three optimizers and rates
each, on 60 seeds, for issue 97.

Pro-MLP runs SGD at 0.1 (the default), SGD at 0.3 and AdaGrad at 0.1.
Pro-OMLP runs AdaGrad at 0.1 (the default), AdaGrad at 0.03, and SGD with
``learning_rate="invscaling"`` from 0.1, floored at 0.01. Every other setting
is ``run_settings.py``'s. Seeds 3 to 62 skip the tuning seeds 0 to 2. Every
arm of a learner runs on the same stream per seed, so their risks pair.

Runs go to worker processes, one torch thread each. Training FLOPs are
counted per run and do not depend on the other runs. Wall-clock times do,
since the runs share the machine. Writes
``docs/experiments/sweeps/periodic-poisson-optimizers.json``, or the file
given as the first argument. Run from the repo root:

    uv run --extra torch python experiments/run_optimizers.py --jobs 10

``--progress`` defaults to the environment variable ``PROLEARN_PROGRESS``, as
in ``run_settings.py``, and ``--progress ""`` turns it off. If the writer it
names cannot be imported, the sweep stops before any run is submitted.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Literal

from run_settings import (
    BUFFER_SIZE,
    EARLY_STOPPING,
    N_FUTURES,
    SETTINGS,
    add_progress,
    check_progress,
    checkpoints,
    close_unrun,
    describe,
    load_writer,
    mlp_params,
    split_stream,
)

from prolearn.model_selection import evaluate_over_time
from prolearn.nn import TorchMLPClassifier
from prolearn.preprocessing import SinusoidalTimeFeatures
from prolearn.prospective import ProspectiveClassifier
from prolearn.resources import ResourceMeter, hardware
from prolearn.results import write_result
from prolearn.weights import UniformWeights

SETTING = "periodic-poisson"
# A sweep is kept apart from the settings' result files, one per setting.
SWEEPS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "sweeps"
SEEDS = range(3, 63)
# Each arm's learner, mode, solver, schedule, starting rate and least rate.
# The first arm of each learner is its default.
ARMS: dict[str, tuple[str, Literal["batch", "online"], str, str, float, float]] = {
    "batch-sgd-0.1": ("Pro-MLP", "batch", "sgd", "constant", 0.1, 0.0),
    "batch-sgd-0.3": ("Pro-MLP", "batch", "sgd", "constant", 0.3, 0.0),
    "batch-adagrad-0.1": ("Pro-MLP", "batch", "adagrad", "constant", 0.1, 0.0),
    "online-adagrad-0.1": ("Pro-OMLP", "online", "adagrad", "constant", 0.1, 0.0),
    "online-adagrad-0.03": ("Pro-OMLP", "online", "adagrad", "constant", 0.03, 0.0),
    "online-sgd-invscaling": ("Pro-OMLP", "online", "sgd", "invscaling", 0.1, 0.01),
}
DEFAULTS = {"Pro-MLP": "batch-sgd-0.1", "Pro-OMLP": "online-adagrad-0.1"}
# The setting's Bayes and chance risks, for the file and a progress tracker.
REFERENCE = {"bayes": {"value": 0.0}, "chance": {"value": 0.5}}


def make_writer(spec: str, slug: str, seed: int, git: dict[str, Any]) -> Any:
    """The progress writer that ``spec`` names, for one run."""
    return load_writer(spec)(
        f"{SETTING}-optimizers-{slug}-seed{seed}",
        n_steps=SETTINGS[SETTING]["n_steps"],
        setting=SETTING,
        arm=slug,
        seed=seed,
        commit=git["sha"],
        dirty=git["dirty"],
        curve_metric="eval/prospective_risk",
        levels={level: entry["value"] for level, entry in REFERENCE.items()},
        hardware=hardware("cpu"),
    )


def run(
    slug: str, seed: int, git: dict[str, Any], progress: str | None = None
) -> dict[str, Any]:
    """Run one arm on one seed, and return its run for the result file.

    With ``progress``, the run makes its writer again in its own process, as
    the first thing it does, and enters it around all its work, so a run that
    fails in setup is recorded as failed. The value entered is
    `evaluate_over_time`'s callback. The writer is thus called twice per run:
    once by the sweep, to show the run as waiting, and once here. A writer
    that records when a run is submitted records it again, at the time it
    starts.
    """
    writer = (
        make_writer(progress, slug, seed, git) if progress else contextlib.nullcontext()
    )
    with writer as callback:
        return run_one(slug, seed, git, callback)


def run_one(
    slug: str, seed: int, git: dict[str, Any], callback: Any = None
) -> dict[str, Any]:
    """Run one arm on one seed, passing each step's record to ``callback``."""
    # One thread per worker. Imported by name, as run_settings.py imports
    # River, so the type check needs no torch.
    importlib.import_module("torch").set_num_threads(1)
    learner_name, mode, solver, schedule, rate, least = ARMS[slug]
    setting = SETTINGS[SETTING]
    X, y, t, futures = split_stream(setting, seed)
    model = TorchMLPClassifier(
        solver=solver,
        learning_rate=schedule,
        learning_rate_init=rate,
        learning_rate_min=least,
        early_stopping=EARLY_STOPPING[learner_name],
        random_state=seed,
    )
    params = {
        **mlp_params(model, mode),
        "learning_rate": model.learning_rate,
        "power_t": model.power_t,
        "learning_rate_min": model.learning_rate_min,
    }
    learner = ProspectiveClassifier(model, SinusoidalTimeFeatures())
    with ResourceMeter(torch_flops=True) as meter:
        series = evaluate_over_time(
            learner,
            X,
            y,
            t,
            futures,
            UniformWeights(setting["horizon"]),
            mode=mode,
            buffer_size=BUFFER_SIZE,
            meter=meter,
            callback=callback,
        )
    return {
        "algorithm": f"{learner_name} {slug.split('-', 1)[1]}",
        "learner": learner_name,
        "arm": slug,
        "default": DEFAULTS[learner_name] == slug,
        "family": f"{mode} MLP",
        "time_features": "harmonic",
        "mode": mode,
        "seed": seed,
        "checkpoints": checkpoints(setting),
        "checkpoint_spacing": "linear",
        "weights": "uniform",
        "horizon": setting["horizon"],
        "n_futures": N_FUTURES,
        **params,
        "git": git,
        "series": series,
    }


def main() -> None:
    """Run every arm on every seed, then write one result file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "out",
        nargs="?",
        type=Path,
        default=SWEEPS / f"{SETTING}-optimizers.json",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--arms", help="comma-separated arms, by default all")
    parser.add_argument(
        "--seeds", help="comma-separated seeds, by default 3 to 62 (for tests)"
    )
    add_progress(
        parser,
        "a progress writer to import, as in run_settings.py. Every run "
        "is submitted before the first starts. "
        "If the sweep fails, the runs not yet started are left as "
        "interrupted",
    )
    args = parser.parse_args()
    check_progress(parser, args.progress)
    slugs = args.arms.split(",") if args.arms else list(ARMS)
    unknown = sorted(set(slugs) - set(ARMS))
    if unknown:
        parser.error(f"unknown arms: {', '.join(unknown)}")
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(SEEDS)
    # The workers run on one thread each, so the environment the file
    # records has the same count.
    importlib.import_module("torch").set_num_threads(1)
    with ResourceMeter() as meter:
        resources = meter.resources()
    git = resources["git"]
    setting = SETTINGS[SETTING]
    plan = [(slug, seed) for slug in slugs for seed in seeds]
    runs: list[dict[str, Any]] = []
    writers: dict[tuple[str, int], Any] = {}
    jobs: dict[Any, tuple[str, int]] = {}
    pool = None
    try:
        # Every run is submitted before the first starts, so a tracker shows
        # the runs still waiting.
        for key in plan if args.progress else []:
            writers[key] = make_writer(args.progress, *key, git)
        pool = ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")
        )
        for slug, seed in plan:
            jobs[pool.submit(run, slug, seed, git, args.progress)] = (slug, seed)
        for done, job in enumerate(as_completed(jobs), 1):
            runs.append(job.result())
            slug, seed = jobs[job]
            print(f"{done}/{len(plan)} {slug} seed {seed}", flush=True)
    except BaseException:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        # A run that raised inside its worker closed its own writer. Every
        # other unfinished run, never submitted, cancelled, still running or
        # lost with a broken pool, is left as interrupted.
        submitted = {key: job for job, key in jobs.items()}
        for key, writer in writers.items():
            job = submitted.get(key)
            if (
                job is None
                or not job.done()
                or job.cancelled()
                or isinstance(job.exception(), BrokenProcessPool)
            ):
                close_unrun(writer)
        raise
    pool.shutdown()
    runs.sort(key=lambda r: (list(ARMS).index(r["arm"]), r["seed"]))
    result = {
        "schema_version": 2,
        "setting": {
            "name": SETTING,
            "params": {
                "n_steps": setting["n_steps"],
                "period": setting["params"]["period"],
                "samples_per_step": describe(setting["samples_per_step"]),
            },
        },
        "reference": REFERENCE,
        "resources": resources,
        "runs": runs,
    }
    print(write_result(args.out, result))


if __name__ == "__main__":
    main()
