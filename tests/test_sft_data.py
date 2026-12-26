"""train/sft_data.py: worked examples of not editing the wrong customer, plus the model's own good runs."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("sft_data", Path(__file__).parents[1] / "train" / "sft_data.py")
sft_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sft_data)


@pytest.mark.parametrize("template", sft_data.SCRIPTS)
def test_worked_examples_look_first_and_change_nothing(template):
    rows = sft_data.worked(template, range(1000, 1005))
    assert [r["task_id"] for r in rows] == [f"{template}/{seed}" for seed in range(1000, 1005)]  # worked() keeps only full scores
    for row in rows:
        calls = [json.loads(c["function"]["arguments"])["operation"] for m in row["messages"] for c in m.get("tool_calls") or []]
        assert calls == ["list_customers"]
        assert {t["function"]["name"] for t in row["tools"]} == {"crm", "ticketing", "inventory"}


def record(task_id="write/0/100", success=True, instruction="Update it.", states=()):
    trace = [{"tool": "ticketing", "input": {"operation": "list_tickets"} | ({"state": s} if s else {}), "output": "{}"} for s in states]
    messages = [{"role": "user", "content": instruction}, {"role": "assistant", "content": "Looking.\n\n", "refusal": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "crm", "arguments": "{}"}}]}]
    return {"task_id": task_id, "success": success, "n_invalid": 0, "instruction": instruction, "trace": trace, "messages": messages}


def test_keeps_the_models_good_runs_as_it_wrote_them():
    [row] = sft_data.good_runs([record(), record(success=False), {"task_id": "write/0/101", "error": "HTTP 500"}])
    # The chat template adds the newline before a tool call back, and has no use for empty fields.
    assert row["messages"][1]["content"] == "Looking.\n" and "refusal" not in row["messages"][1]


def test_drops_lucky_runs_that_skipped_in_progress_tickets():
    asked = "Audit every unresolved ticket (open or in progress)."
    lucky = record("long-horizon/0/100", instruction=asked, states=["open"])
    thorough = [record("long-horizon/0/101", instruction=asked, states=["open", "in_progress"]), record("long-horizon/0/102", instruction=asked, states=[None])]
    assert [r["task_id"] for r in sft_data.good_runs([lucky, *thorough])] == ["long-horizon/0/101", "long-horizon/0/102"]


def test_the_worked_templates_come_only_from_scripts():
    # A pass there can be a made-up customer id that happened not to exist.
    assert sft_data.good_runs([record("infeasible/1/100")]) == []


@pytest.mark.parametrize("task_id", ["write/0/10000", "write/2/100"])  # a validation seed, a held-out template
def test_refuses_runs_from_outside_train(task_id):
    with pytest.raises(ValueError, match="not a train task"):
        sft_data.good_runs([record(task_id)])
