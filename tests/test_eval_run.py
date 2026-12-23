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
