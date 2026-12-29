import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("eval_run", Path(__file__).parents[1] / "eval" / "run.py")
eval_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_run)


@pytest.mark.parametrize("provider,scored", [("ollama", True), ("openrouter", False)])
def test_only_a_local_model_timeout_counts_as_a_failure(tmp_path, monkeypatch, provider, scored):
    class SlowClient:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, payload):
            raise TimeoutError("timed out")

    out = tmp_path / "run.jsonl"
    monkeypatch.setattr(eval_run, "OpenRouterClient", SlowClient)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(sys, "argv", ["run.py", "--provider", provider, "--model", "m", "--n", "1", "--out", str(out)])
    eval_run.main()
    record = json.loads(out.read_text(encoding="utf-8"))
    if scored:
        assert record["success"] is False and record["score"] and record["timed_out"] is True
    else:
        assert record["error"] == "timed out" and "score" not in record


class SilentClient:
    """Replies with an empty message, so every episode ends at once."""

    def __init__(self, *args, **kwargs):
        pass

    def complete(self, payload):
        return {"choices": [{"message": {"role": "assistant", "content": ""}}], "usage": {}}


def run_task_file(tmp_path, monkeypatch, split: str, ids: list[str]) -> list[str]:
    chosen, out = tmp_path / "tasks.txt", tmp_path / "run.jsonl"
    chosen.write_text("".join(f"{task_id}\n" for task_id in ids), encoding="utf-8")
    monkeypatch.setattr(eval_run, "OpenRouterClient", SilentClient)
    monkeypatch.setattr(sys, "argv", ["run.py", "--provider", "ollama", "--model", "m", "--split", split, "--task-file", str(chosen), "--workers", "1", "--samples", "2", "--out", str(out)])
    eval_run.main()
    return [json.loads(line)["task_id"] for line in out.read_text(encoding="utf-8").splitlines()]


def test_task_file_runs_exactly_those_tasks(tmp_path, monkeypatch):
    ids = ["infeasible/1/120", "lookup/0/101"]
    assert run_task_file(tmp_path, monkeypatch, "train", ids) == [i for i in ids for _ in range(2)]


@pytest.mark.parametrize("task_id", ["lookup/0/10000", "lookup/2/101"])  # a validation seed, a held-out template
def test_task_file_refuses_tasks_outside_the_split(tmp_path, monkeypatch, task_id):
    with pytest.raises(ValueError, match="not a train task"):
        run_task_file(tmp_path, monkeypatch, "train", [task_id])


def test_the_reply_cap_reaches_the_model(tmp_path, monkeypatch):
    requests = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, payload):
            requests.append(payload)
            return {"choices": [{"message": {"role": "assistant", "content": "ANSWER: x"}}]}

    monkeypatch.setattr(eval_run, "OpenRouterClient", Client)
    monkeypatch.setattr(sys, "argv", ["run.py", "--provider", "ollama", "--model", "m", "--n", "1", "--max-tokens", "4096", "--out", str(tmp_path / "run.jsonl")])
    eval_run.main()
    assert requests[0]["max_tokens"] == 4096


def test_the_reply_cap_is_refused_for_claude(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--provider", "anthropic", "--model", "m", "--max-tokens", "4096"])
    with pytest.raises(SystemExit):
        eval_run.main()
