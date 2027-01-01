"""Check the published arms a pull request changes, as a required check.

Public figures draw from ``results/``, so a pull request that changes it must
leave every arm it touches complete and of reviewed code. An arm it touches
and leaves in place, ``results/<setting>/<arm>/``, must have:

- a folder for every seed in ``run_settings.SEEDS``, ``seed<N>``, whose
  run records that seed,
- every seed finished, with a record at every planned checkpoint, and no
  ``failed.json``,
- each run's ``tree`` the tree of a commit in the target branch's history,
  ``--base``, not of the pull request's own commits. ``results/`` may
  differ, since no run reads it: a publish that merges while the code is in
  review changes nothing a run depends on,
- its runs valid against the result schema.

A pull request that removes a whole arm passes: the arm is gone, not
incomplete. One that removes some of an arm's seeds fails.

Published folders hold no ``failed.json``, since ``runboard publish`` copies
only ``config.json`` and ``metrics.jsonl``. So this check cannot see a run
that failed before it was published. ``runboard publish`` refuses those.

Run from the repository's top, in the pull request's merge commit:

    uv run python experiments/check_results.py --base <target branch's commit>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from result_folders import CONFIG_NAME, FAILED_NAME, FOLDER, finished, read_runs
from run_settings import SEEDS

from prolearn.results import _validate


def git(root: Path, *args: str) -> str:
    """Run git in ``root`` and return its output."""
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def code(root: Path, tree: str) -> frozenset[str]:
    """The top-level entries of ``tree``, each with its mode, type and hash, but
    the folder ``results/``."""
    # Without -z, git quotes a newline in a name, so each line is one entry.
    entries = git(root, "ls-tree", tree).split("\n")
    return frozenset(e for e in entries if e and not _is_results(e))


def _is_results(entry: str) -> bool:
    """Whether a line of ``git ls-tree`` is the folder ``results/``."""
    fields, name = entry.split("\t", 1)
    return name == FOLDER and fields.split()[1] == "tree"


def on_base(root: Path, tree: object, trees: Iterable[str]) -> bool:
    """Whether ``tree`` is one of ``trees``, or differs from one in ``results/`` alone.

    A squash merge leaves the tree of the branch it merged on no branch, so a
    tree missing here is fetched from ``origin`` by its hash. One that cannot
    be fetched is not on the base.
    """
    if not isinstance(tree, str) or not re.fullmatch(r"[0-9a-f]{40}", tree):
        return False
    if tree in trees:
        return True
    try:
        try:
            kind = git(root, "cat-file", "-t", tree)
        except subprocess.CalledProcessError:
            git(root, "fetch", "-q", "--no-tags", "origin", tree)
            kind = git(root, "cat-file", "-t", tree)
        # ls-tree also reads a commit, but a run must name its tree.
        if kind.strip() != "tree":
            return False
        ran = code(root, tree)
    except subprocess.CalledProcessError:
        return False
    return any(code(root, other) == ran for other in trees)


def touched_arms(root: Path, base: str) -> set[tuple[str, str]]:
    """Each ``(setting, arm)`` with a file the pull request changes."""
    fork = git(root, "merge-base", base, "HEAD").strip()
    changed = git(root, "diff", "--name-only", fork, "HEAD", "--", FOLDER)
    arms = set()
    for line in changed.splitlines():
        parts = Path(line).parts
        if len(parts) >= 4:  # results/<setting>/<arm>/...
            arms.add((parts[1], parts[2]))
    return arms


def problems(root: Path, base: str, seeds: Iterable[int] = SEEDS) -> list[str]:
    """What is wrong with each arm the pull request changes and keeps."""
    # Newest first, so a recent run's tree is found soon.
    trees = list(dict.fromkeys(git(root, "log", "--format=%T", base).split()))
    known: dict[str, bool] = {}
    found = []
    for setting, arm in sorted(touched_arms(root, base)):
        folder = root / FOLDER / setting / arm
        name = f"{setting}/{arm}"
        if not folder.exists():
            continue  # the whole arm is removed
        present = {p.name for p in folder.glob("seed*") if p.is_dir()}
        missing = [seed for seed in seeds if f"seed{seed}" not in present]
        if missing:
            found.append(f"{name}: no seed {', '.join(map(str, missing))}")
        for run in sorted(folder.glob("seed*")):
            where = f"{name}/{run.name}"
            try:
                config = json.loads((run / CONFIG_NAME).read_text())
                done = finished(run)
            except (OSError, ValueError, KeyError, TypeError) as error:
                found.append(f"{where}: {CONFIG_NAME} or its metrics: {error}")
                continue
            if (run / FAILED_NAME).exists():
                found.append(f"{where}: it failed, with {FAILED_NAME}")
            elif not done:
                found.append(f"{where}: no record at every planned checkpoint")
            # The folder's seed must be the one its run records, at the top
            # of config.json and in its run.
            digits = run.name.removeprefix("seed")
            expected = int(digits) if digits.isdigit() else None
            recorded = [config.get("seed"), (config.get("run") or {}).get("seed")]
            if expected is None or any(seed != expected for seed in recorded):
                found.append(f"{where}: its run records seed {recorded}")
            tree = config.get("tree") if isinstance(config, dict) else None
            if str(tree) not in known:
                known[str(tree)] = on_base(root, tree, trees)
            if not known[str(tree)]:
                found.append(f"{where}: tree {tree} is not on {base}")
        try:
            result = read_runs(root, setting, arms=[arm])
            if result["runs"]:
                _validate(result)
        except (OSError, ValueError, KeyError, TypeError) as error:
            found.append(f"{name}: not a valid result: {error}")
    return found


def main() -> int:
    """Print every problem, and fail if there is one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        required=True,
        help="the target branch's commit, whose history the trees must be in",
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    found = problems(args.root.resolve(), args.base)
    for line in found:
        print(line, file=sys.stderr)
    if not found:
        arms = len(touched_arms(args.root.resolve(), args.base))
        print(f"{arms} changed arm(s) checked")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
