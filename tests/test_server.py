import json
import os
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from heptapod_gym.client import HeptapodClient
from heptapod_gym.env import MAX_TURNS
from heptapod_gym.server import HeptapodAction, HeptapodEnvironment, app
from heptapod_gym.tasks import make_task

TASK = "write/0/10000"  # one CRM email update


def oracle_actions(task_id):
    family, template, seed = task_id.split("/")
    task = make_task(family, int(template), int(seed))
    change = task.expected_diff[0]
    return [
        HeptapodAction(tool_name="crm", arguments={"operation": "list_customers"}),
        HeptapodAction(tool_name="crm", arguments={"operation": "update_customer", "customer_id": change.key, change.field: change.value}),
        HeptapodAction(answer="Updated.\nANSWER: done"),
    ]


@pytest.fixture
def env():
    env = HeptapodEnvironment()
    yield env
    env.close()


def test_reset_shows_the_task_and_tools(env):
    obs = env.reset(task_id=TASK)
    assert obs.task_id == TASK and obs.instruction and "ANSWER:" in obs.system
    assert {t["name"] for t in obs.tools} == {"crm", "ticketing", "inventory"}
    assert not obs.done and env.state.task_id == TASK and env.state.step_count == 0


def test_oracle_episode_scores_1_and_a_wrong_answer_scores_0(env):
    env.reset(task_id=TASK)
    *calls, answer = oracle_actions(TASK)
    for action in calls:
        obs = env.step(action)
        assert not obs.is_error and not obs.done
    final = env.step(answer)
    assert final.done and final.reward == 1.0 and final.score["success"]

    env.reset(task_id=TASK)
    final = env.step(HeptapodAction(answer="ANSWER: done"))
    assert final.done and final.reward == 0.0 and final.score["missing_changes"]


def test_validation_probe_is_an_oracle_episode(env):
    # `openenv validate` replays this plan against the image; keep it a full-score episode.
    plan = json.loads((Path(__file__).parents[1] / "validation" / "runtime.json").read_text())
    env.reset(seed=plan["reset"]["seed"], episode_id=plan["reset"]["episode_id"], **plan["reset"]["options"])
    for action in plan["actions"]:
        obs = env.step(HeptapodAction(**action))
    assert obs.done and obs.reward == 1.0


def test_bad_calls_come_back_as_data(env):
    env.reset(task_id=TASK)
    obs = env.step(HeptapodAction(tool_name="crm", arguments="{oops"))
    assert obs.is_error and not obs.done
    obs = env.step(HeptapodAction(tool_name="nope", arguments={}))
    assert obs.is_error
    assert env.step(HeptapodAction(answer="ANSWER: x")).score["reward"] == pytest.approx(-0.02)


def test_turn_limit_ends_and_scores_the_episode(env):
    env.reset(task_id=TASK)
    for _ in range(MAX_TURNS):
        obs = env.step(HeptapodAction(tool_name="crm", arguments={"operation": "list_customers"}))
    assert obs.done and obs.reward == 0.0 and obs.score["success"] is False
    after = env.step(HeptapodAction(answer="ANSWER: done"))
    assert after.done and after.is_error  # nothing left to play


def test_reset_samples_a_task_from_a_split_by_seed(env):
    a = env.reset(split="validation", seed=7).task_id
    assert a == env.reset(split="validation", seed=7).task_id
    assert 10000 <= int(a.rsplit("/", 1)[1]) < 10500


@pytest.mark.parametrize("kwargs", [{"task_id": "nope"}, {"task_id": "lookup/99/1"}, {"split": "nope"}])
def test_reset_rejects_bad_task_requests(env, kwargs):
    with pytest.raises(ValueError):
        env.reset(**kwargs)


def test_action_needs_exactly_one_of_a_tool_call_or_an_answer():
    with pytest.raises(ValueError):
        HeptapodAction()
    with pytest.raises(ValueError):
        HeptapodAction(tool_name="crm", answer="x")


def play_oracle_through_client(url):
    with HeptapodClient(base_url=url).sync() as client:
        result = client.reset(task_id=TASK)
        assert result.observation.task_id == TASK and len(result.observation.tools) == 3
        for action in oracle_actions(TASK):
            result = client.step(action)
        assert result.done and result.reward == 1.0 and result.observation.score["success"]
        assert client.state().task_id == TASK
        result = client.reset(task_id=TASK)
        result = client.step(HeptapodAction(answer="ANSWER: done"))
        assert result.done and result.reward == 0.0


def test_client_over_the_server_matches_the_direct_env():
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    try:
        play_oracle_through_client(f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}")
    finally:
        server.should_exit = True


@pytest.mark.skipif(not os.environ.get("HEPTAPOD_GYM_URL"), reason="set HEPTAPOD_GYM_URL to test a running server or container")
def test_running_server_scores_an_oracle_episode():
    # CI runs this against the Docker image (.github/workflows/ci.yml, container job).
    play_oracle_through_client(os.environ["HEPTAPOD_GYM_URL"])


def test_reset_can_turn_faults_off_or_up(env):
    task_id = "fault-recovery/0/10000"
    env.reset(task_id=task_id, faults="off")
    assert not any(env.step(HeptapodAction(tool_name="ticketing", arguments={"operation": "list_tickets"})).is_error for _ in range(4))
    env.reset(task_id=TASK, faults="up")
    assert [env.step(HeptapodAction(tool_name="ticketing", arguments={"operation": "list_tickets"})).is_error for _ in range(3)] == [False, False, True]
