"""train/pick_tasks.py keeps the tasks a model solves sometimes, the only ones GRPO learns from."""

import json
import runpy
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "train" / "pick_tasks.py"


def pick(tmp_path, monkeypatch, outcomes: dict[str, str]) -> list[str]:
    """Outcomes per task: p(ass), f(ail) or e(rror) for each sample."""
    lines = [
        {"task_id": task} | ({"error": "HTTP 500"} if o == "e" else {"success": o == "p"})
        for task, samples in outcomes.items() for o in samples
    ]
    results, out = tmp_path / "results.jsonl", tmp_path / "tasks.txt"
    results.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setattr(sys, "argv", ["pick_tasks.py", str(results), "--samples", "4", "--out", str(out)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    return out.read_text().split()


def test_keeps_only_tasks_with_mixed_results(tmp_path, monkeypatch, capsys):
    kept = pick(tmp_path, monkeypatch, {"lookup/0/0": "pfff", "lookup/0/1": "ffff", "write/1/0": "pppp", "write/1/1": "pppf"})
    assert kept == ["lookup/0/0", "write/1/1"]
    assert "kept 2 of 4 tasks" in capsys.readouterr().out


def test_ignores_tasks_without_every_sample(tmp_path, monkeypatch):
    # The run stopped at its time limit, or the server failed: too little to judge the task.
    assert pick(tmp_path, monkeypatch, {"lookup/0/0": "pf", "lookup/0/1": "pfpe", "lookup/0/2": "ppff"}) == ["lookup/0/2"]


def test_fails_when_nothing_is_kept(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no task"):
        pick(tmp_path, monkeypatch, {"lookup/0/0": "ffff"})
