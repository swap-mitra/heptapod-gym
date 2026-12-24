import inspect
import threading
import time

import pytest
import uvicorn
from adapters.crm import CrmAdapter
from adapters.inventory import InventoryAdapter
from adapters.ticketing import TicketingAdapter
from transformers.utils import get_json_schema

from heptapod_gym.env import MAX_TURNS
from heptapod_gym.server import app
from heptapod_gym.tasks import task_by_id
from heptapod_gym.trl_env import HeptapodToolEnv, dataset, dataset_of, heptapod_reward, heptapod_shaped_reward

TASK = "write/0/10000"  # one CRM email update


@pytest.fixture(scope="module")
def url():
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True


@pytest.fixture
def env(url):
    with HeptapodToolEnv(url) as env:
        yield env


def completion(text):
    """The end of a TRL conversational completion: tool turns, then the final assistant message."""
    return [{"role": "assistant", "content": "", "tool_calls": []}, {"role": "tool", "content": "{}"}, {"role": "assistant", "content": text}]


@pytest.mark.parametrize("adapter", [CrmAdapter, TicketingAdapter, InventoryAdapter])
def test_tool_schemas_match_heptapods(adapter):
    # What the policy sees in training is what models see in eval: same names, types, enums, required.
    schema = get_json_schema(getattr(HeptapodToolEnv, adapter.name))["function"]
    expected = adapter.input_schema
    assert schema["name"] == adapter.name and schema["description"] == adapter.description.strip()
    assert schema["parameters"]["required"] == expected["required"]
    for name, prop in expected["properties"].items():
        got = schema["parameters"]["properties"][name]
        assert got["type"] == prop["type"] and got.get("enum") == prop.get("enum"), name
        if prop.get("description"):
            assert got["description"] == prop["description"]
    assert schema["parameters"]["properties"].keys() == expected["properties"].keys()


def test_public_methods_are_reset_and_the_tools():
    # TRL exposes every public method except reset and get_reward as a tool (found by the CPU smoke run).
    public = {name for name, _ in inspect.getmembers(HeptapodToolEnv, predicate=inspect.isfunction) if not name.startswith("_")}
    assert public == {"reset", "crm", "ticketing", "inventory"}


def test_dataset_rows_hold_the_prompt_and_task_id():
    rows = dataset("validation", 3)
    assert len(rows) == 3 and rows[0]["task_id"] == "lookup/0/10000"
    system, user = rows[0]["prompt"]
    assert system["role"] == "system" and "ANSWER:" in system["content"]
    assert user == {"role": "user", "content": task_by_id("lookup/0/10000").instruction}


def test_dataset_rows_can_set_the_fault_level():
    assert {row["faults"] for row in dataset("train", 3, faults="off")} == {"off"}
    assert "faults" not in dataset("train", 1)[0]


def test_shaped_reward_credits_a_write_without_its_answer(env):
    task = task_by_id(TASK)
    change = task.expected_diff[0]
    env.reset(task_id=TASK)
    env.crm(operation="update_customer", customer_id=change.key, **{change.field: change.value})
    expected = 1 / (len(task.expected_diff) + len(task.answer_facts))
    assert heptapod_shaped_reward(completions=[completion("Updated.")], environments=[env]) == [pytest.approx(expected)]
    assert heptapod_reward(completions=[completion("Updated.")], environments=[env]) == [0.0]


def test_dataset_can_be_a_list_of_train_tasks():
    rows = dataset("train", 30)
    ids = [rows[7]["task_id"], rows[2]["task_id"]]
    assert dataset_of(ids) == [rows[7], rows[2]]
    assert dataset_of(ids[:1], faults="off") == [rows[7] | {"faults": "off"}]


@pytest.mark.parametrize("task_id", ["lookup/0/10000", "lookup/2/0", "lookup/0/20000", "billing-lookup/0/30000", "lookup/9/0"])
def test_a_task_list_refuses_anything_outside_train(task_id):
    with pytest.raises(ValueError):
        dataset_of(["lookup/0/1", task_id])


def test_dataset_refuses_the_ood_split():
    # Billing is held out of training, and the TRL env has no billing tool.
    with pytest.raises(ValueError, match="ood"):
        dataset("ood", 1)


def test_oracle_rollout_scores_1(env):
    change = task_by_id(TASK).expected_diff[0]
    assert env.reset(prompt=[], task_id=TASK) is None  # the prompt is already in the dataset row
    assert '"success": true' in env.crm(operation="list_customers")
    assert '"success": true' in env.crm(operation="update_customer", customer_id=change.key, **{change.field: change.value})
    assert heptapod_reward(completions=[completion("Updated.\nANSWER: done")], environments=[env]) == [1.0]


def test_wrong_rollouts_score_0(env):
    env.reset(task_id=TASK)
    assert heptapod_reward(completions=[completion("ANSWER: done")], environments=[env]) == [0.0]
    # A rollout that ends on a tool call (TRL's iteration cap) is scored as unanswered.
    env.reset(task_id=TASK)
    env.crm(operation="list_customers")
    assert heptapod_reward(completions=[[{"role": "tool", "content": "{}"}]], environments=[env]) == [0.0]


def test_tool_errors_come_back_as_data(env):
    env.reset(task_id=TASK)
    assert '"success": false' in env.crm(operation="get_customer", customer_id="C-0000")
    assert "error" in env.inventory(operation="no_such_operation")


def test_turn_limit_ends_the_episode_and_scores_0(env):
    env.reset(task_id=TASK)
    for _ in range(MAX_TURNS):
        env.crm(operation="list_customers")
    assert "episode is over" in env.crm(operation="list_customers")
    assert heptapod_reward(completions=[completion("ANSWER: done")], environments=[env]) == [0.0]
