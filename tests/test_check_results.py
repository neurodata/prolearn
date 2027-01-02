"""The required check on the published arms a pull request changes."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from _helpers import ROOT
from check_results import PATHS, on_base, problems

ARM = Path("results") / "periodic-poisson" / "batch-mlp"
SEEDS = range(5)
# What a run of the fixture's repository reads.
CODE = ("code.py", "src")


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return its output."""
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def commit(repo: Path, message: str) -> str:
    """Commit everything, and return the commit."""
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def publish(repo: Path, tree: str) -> None:
    """Copy the committed arm in, with each run's tree set to ``tree``."""
    shutil.copytree(ROOT / ARM, repo / ARM, dirs_exist_ok=True)
    for config in (repo / ARM).glob("seed*/config.json"):
        data = json.loads(config.read_text())
        config.write_text(json.dumps({**data, "tree": tree}))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository whose main has one commit of code, and a pull request
    branch from it."""
    if not (ROOT / ARM).is_dir():
        pytest.skip(f"no {ARM} to copy")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "user.email", "t@t")
    (repo / "code.py").write_text("x = 1\n")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "a.md").write_text("x")
    commit(repo, "code")
    git(repo, "checkout", "-q", "-b", "pr")
    return repo


def main_tree(repo: Path) -> str:
    """The tree of main's last commit."""
    return git(repo, "rev-parse", "main^{tree}")


def check(repo: Path) -> list[str]:
    """The problems the check finds, against main."""
    return problems(repo, "main", SEEDS, CODE)


def test_a_complete_arm_of_code_on_main_passes(repo: Path) -> None:
    """Every seed, finished, of code on main, passes."""
    publish(repo, main_tree(repo))
    commit(repo, "publish")
    assert check(repo) == []


def drop_seed(arm: Path) -> None:
    """Remove the last seed."""
    shutil.rmtree(arm / "seed4")


def fail_seed(arm: Path) -> None:
    """Mark the first seed failed."""
    (arm / "seed0" / "failed.json").write_text("{}")


def cut_seed(arm: Path) -> None:
    """Keep only the first checkpoint of the second seed."""
    metrics = arm / "seed1" / "metrics.jsonl"
    metrics.write_text(metrics.read_text().splitlines()[0] + "\n")


def break_seed(arm: Path) -> None:
    """Make the third seed's config not JSON."""
    (arm / "seed2" / "config.json").write_text("not json")


def relabel_seed(arm: Path) -> None:
    """Record seed 5 in the last seed's folder, so five folders hold four of
    the five seeds."""
    config = arm / "seed4" / "config.json"
    data = json.loads(config.read_text())
    data["seed"] = 5
    data["run"]["seed"] = 5
    config.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (drop_seed, "no seed 4"),
        (fail_seed, "it failed"),
        (cut_seed, "seed1: no record at every planned checkpoint"),
        (break_seed, "seed2: config.json or its metrics"),
        (relabel_seed, "seed4: its run records seed [5, 5]"),
    ],
    ids=["missing-seed", "failed", "unfinished", "malformed", "relabeled"],
)
def test_an_incomplete_arm_fails(
    repo: Path, change: Callable[[Path], object], why: str
) -> None:
    """A missing, failed, unfinished, malformed or relabeled seed fails."""
    publish(repo, main_tree(repo))
    change(repo / ARM)
    commit(repo, "publish")
    assert any(why in line for line in check(repo)), check(repo)


def test_code_and_its_runs_pass_together(repo: Path) -> None:
    """A pull request may hold both new code and the runs it made."""
    publish(repo, tree_with(repo, "code.py"))
    commit(repo, "publish")
    assert check(repo) == []


def test_code_the_pull_request_then_changed_fails(repo: Path) -> None:
    """Runs of an earlier version of the pull request's code are refused."""
    publish(repo, tree_with(repo, "code.py"))
    commit(repo, "publish")
    (repo / "code.py").write_text("x = 3\n")
    commit(repo, "change the code after its runs")
    assert all("is not in this pull request" in line for line in check(repo))
    assert len(check(repo)) == len(SEEDS)


def test_the_merge_ci_checks_out_passes(repo: Path) -> None:
    """Code and its runs pass in the merge commit, though main has changed
    other code meanwhile."""
    publish(repo, tree_with(repo, "code.py"))
    commit(repo, "publish")
    git(repo, "checkout", "-q", "main")
    (repo / "src" / "a.py").write_text("x = 9\n")
    commit(repo, "other code")
    git(repo, "checkout", "-q", "--detach")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    assert check(repo) == []


def tree_with(repo: Path, path: str) -> str:
    """The tree of a commit that changes ``path`` alone."""
    (repo / path).parent.mkdir(exist_ok=True)
    (repo / path).write_text("x = 2\n")
    commit(repo, f"change {path}")
    return git(repo, "rev-parse", "HEAD^{tree}")


@pytest.mark.parametrize("path", ["docs/a.md", "results/other.json", "new.txt"])
def test_a_change_no_run_reads_passes(repo: Path, path: str) -> None:
    """A run's tree may differ from main's in what no run reads."""
    tree = tree_with(repo, path)
    assert tree != main_tree(repo)
    publish(repo, tree)
    commit(repo, "publish")
    assert check(repo) == []


@pytest.mark.parametrize("path", ["code.py", "src/a.py", "src/new.py"])
def test_code_that_is_nowhere_fails(repo: Path, path: str) -> None:
    """A run of code in neither main nor the pull request is refused."""
    tree = tree_with(repo, path)
    git(repo, "reset", "-q", "--hard", "main")
    publish(repo, tree)
    commit(repo, "publish")
    assert len(check(repo)) == len(SEEDS)


def test_a_squashed_branch_s_tree_is_fetched(repo: Path, tmp_path: Path) -> None:
    """A tree this clone lacks is fetched from origin by its hash, even after
    its branch is deleted."""
    git(repo, "checkout", "-q", "-b", "squashed")
    tree = tree_with(repo, "docs/a.md")
    git(repo, "checkout", "-q", "main")
    git(repo, "branch", "-q", "-D", "squashed")
    git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    clone = tmp_path / "clone"
    url = f"file://{repo}"
    git(tmp_path, "clone", "-q", "--single-branch", "-b", "main", url, str(clone))
    with pytest.raises(subprocess.CalledProcessError):
        git(clone, "cat-file", "-e", tree)
    assert on_base(clone, tree, [main_tree(repo)], CODE)
    git(clone, "cat-file", "-e", tree)


@pytest.mark.parametrize("tree", [None, 3, "", "HEAD", "--upload-pack=x", "f" * 40])
def test_a_tree_that_is_no_known_hash_fails(repo: Path, tree: object) -> None:
    """A run that names no tree, or one that nobody has, is refused."""
    assert not on_base(repo, tree, [main_tree(repo)], CODE)


def test_a_commit_s_hash_is_no_tree(repo: Path) -> None:
    """A run that names main's commit in place of its tree is refused."""
    assert not on_base(repo, git(repo, "rev-parse", "main"), [main_tree(repo)], CODE)


def test_trees_with_no_code_do_not_match(repo: Path) -> None:
    """Two trees that hold none of the paths are not the same code."""
    tree = tree_with(repo, "docs/a.md")
    assert not on_base(repo, tree, [main_tree(repo)], ["absent"])


def imported(name: str, seen: set[str]) -> set[str]:
    """``experiments/<name>.py`` and every script there it imports, in turn."""
    seen.add(name)
    for node in ast.walk(ast.parse((ROOT / "experiments" / f"{name}.py").read_text())):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        for module in {module.split(".")[0] for module in modules} - {""}:
            # A package would need its folder listed, and its modules walked.
            assert not (ROOT / "experiments" / module).is_dir()
            if (ROOT / "experiments" / f"{module}.py").exists() and module not in seen:
                imported(module, seen)
    return seen


def test_run_paths_lists_everything_a_run_reads() -> None:
    """The package, its workers, its dependencies, and each script that
    run_settings.py imports are listed, and every path listed exists."""
    scripts = {f"experiments/{name}.py" for name in imported("run_settings", set())}
    assert set(PATHS) == scripts | {"src", "baselines", "pyproject.toml", "uv.lock"}
    assert all((ROOT / path).exists() for path in PATHS)


def test_an_invalid_result_fails(repo: Path) -> None:
    """An arm whose runs break the result schema fails."""
    publish(repo, main_tree(repo))
    config = repo / ARM / "seed0" / "config.json"
    data = json.loads(config.read_text())
    config.write_text(json.dumps({**data, "run": {**data["run"], "seed": "zero"}}))
    commit(repo, "publish")
    assert any("not a valid result" in line for line in check(repo)), check(repo)


@pytest.fixture
def published(repo: Path) -> Path:
    """The repository with the arm already published on main."""
    git(repo, "checkout", "-q", "main")
    publish(repo, main_tree(repo))
    commit(repo, "publish")
    git(repo, "checkout", "-q", "-B", "pr")
    return repo


def test_removing_a_whole_arm_passes(published: Path) -> None:
    """Removing a whole arm is a choice, not an incomplete arm."""
    shutil.rmtree(published / ARM)
    commit(published, "unpublish the arm")
    assert check(published) == []


def test_removing_some_seeds_of_a_kept_arm_fails(published: Path) -> None:
    """An arm that stays must keep every seed."""
    shutil.rmtree(published / ARM / "seed2")
    commit(published, "drop a seed")
    assert check(published) == ["periodic-poisson/batch-mlp: no seed 2"]


def test_an_untouched_arm_is_not_checked(published: Path) -> None:
    """Only the arms a pull request changes are checked."""
    (published / "code.py").write_text("x = 3\n")
    commit(published, "code only")
    assert check(published) == []
