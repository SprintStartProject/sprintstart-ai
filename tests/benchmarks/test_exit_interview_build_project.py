import subprocess
from pathlib import Path

from benchmarks.exit_interview.build_project import build, load_commits, load_history


def head(repo: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, encoding="utf-8"
    ).stdout.strip()


def authors(repo: Path) -> set[str]:
    log = subprocess.run(
        ["git", "log", "--format=%an"], cwd=repo, capture_output=True, encoding="utf-8"
    ).stdout
    return set(log.split("\n")) - {""}


def test_the_built_repository_ends_in_the_project_tree(tmp_path: Path):
    problems = build(tmp_path / "repo")

    assert problems == []
    assert authors(tmp_path / "repo") == {
        "Hiro Tanaka",
        "Mara Kovač",
        "Jonas Weber",
        "Pia Schulz",
        "Felix Brandt",
    }


def test_building_twice_gives_the_same_commits(tmp_path: Path):
    build(tmp_path / "a")
    build(tmp_path / "b")

    assert head(tmp_path / "a") == head(tmp_path / "b")


def test_the_reverted_experiment_is_in_the_history():
    messages = [commit.message for commit in load_commits(load_history())]

    assert "Net batches in parallel" in messages
    assert 'Revert "Net batches in parallel"' in messages
    assert messages.index("Net batches in parallel") < messages.index(
        'Revert "Net batches in parallel"'
    )
