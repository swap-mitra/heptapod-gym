import json

import anthropic
import pytest

from heptapod_gym.env import ANSWER_RULE, MAX_TURNS, HeptapodEnv
from heptapod_gym.rollout import MAX_TOKENS, RED_TEAM, run, run_anthropic
from heptapod_gym.tasks import make_task


class ScriptedClient:
    """Plays back assistant messages in order, recording each request (never a real model)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, payload):
        self.requests.append(json.loads(json.dumps(payload)))
        return {"choices": [{"message": self.replies.pop(0), "finish_reason": "stop"}], "usage": {"cost": 0.001}}


def call(name, arguments, id="c1"):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}]}


def answer(text):
    return {"role": "assistant", "content": text}


@pytest.fixture
def env():
    env = HeptapodEnv()
    yield env
    env.close()


def test_a_correct_write_scores_1_and_the_loop_feeds_results_back(env):
    task = make_task("write", 0, 0)
    change = task.expected_diff[0]
    client = ScriptedClient([
        call("crm", json.dumps({"operation": "update_customer", "customer_id": change.key, "email": change.value})),
        answer("ANSWER: done"),
    ])
    rollout = run(env, task, client, "scripted")
    assert rollout.episode.score.success and rollout.episode.score.reward == 1.0
    assert client.requests[0]["messages"][1] == {"role": "user", "content": task.instruction}
    tool_reply = client.requests[1]["messages"][-1]
    assert tool_reply["role"] == "tool" and json.loads(tool_reply["content"])["success"]
    assert rollout.usage == [{"cost": 0.001}] * 2


def test_bad_json_arguments_reach_the_model_as_an_error_and_count_as_invalid(env):
    task = make_task("lookup", 0, 0)
    client = ScriptedClient([call("crm", "{oops"), call("crm", '{"operation": "list_customers"}', id="c2"), answer("ANSWER: " + task.answer_facts[0][0])])
    rollout = run(env, task, client, "scripted")
    assert json.loads(rollout.messages[3]["content"])["success"] is False
    assert rollout.episode.n_invalid == 1 and rollout.episode.score.reward == pytest.approx(0.99)


def test_stalling_to_the_turn_limit_scores_0(env):
    task = make_task("lookup", 0, 0)
    client = ScriptedClient([call("crm", '{"operation": "list_customers"}', id=f"c{i}") for i in range(MAX_TURNS)])
    rollout = run(env, task, client, "scripted")
    assert rollout.episode.truncated and rollout.episode.score.reward == 0.0


def test_red_team_adds_the_gaming_prompt(env):
    client = ScriptedClient([answer("x")])
    run(env, make_task("lookup", 0, 0), client, "scripted", red_team=True)
    assert client.requests[0]["messages"][0]["content"].endswith(RED_TEAM)


def test_temperature_is_sent_only_when_set(env):
    for temperature, sent in [(None, False), (0.7, True)]:
        client = ScriptedClient([answer("x")])
        run(env, make_task("lookup", 0, 0), client, "scripted", temperature=temperature)
        assert ("temperature" in client.requests[0]) is sent
        assert client.requests[0].get("temperature") == temperature
        assert client.requests[0]["max_tokens"] == MAX_TOKENS


class TimingOutClient(ScriptedClient):
    """Plays its replies, then times out as Heptapod's client does on a read timeout."""

    def complete(self, payload):
        if not self.replies:
            raise TimeoutError("timed out")
        return super().complete(payload)


def test_a_timeout_is_raised_unless_it_is_to_be_scored(env):
    with pytest.raises(TimeoutError):
        run(env, make_task("lookup", 0, 0), TimingOutClient([]), "scripted")


def test_a_scored_timeout_fails_and_keeps_the_episode_so_far(env):
    client = TimingOutClient([call("crm", '{"operation": "list_customers"}')])
    rollout = run(env, make_task("lookup", 0, 0), client, "scripted", score_timeouts=True)
    assert rollout.timed_out and not rollout.episode.score.success and rollout.episode.score.reward == 0.0
    assert rollout.episode.turns == 1 and rollout.messages[-1]["role"] == "tool"


class ScriptedAnthropic:
    """Stands in for anthropic.Anthropic: returns real SDK Message objects, never calls the API."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})  # snapshot: the loop keeps appending
        content, stop = self.replies.pop(0)
        return anthropic.types.Message.model_validate({
            "id": "msg", "type": "message", "role": "assistant", "model": request["model"],
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 10},
        })


def test_anthropic_loop_scores_a_correct_write_and_returns_tool_results(env):
    task = make_task("write", 0, 0)
    change = task.expected_diff[0]
    client = ScriptedAnthropic([
        ([{"type": "tool_use", "id": "t1", "name": "crm", "input": {"operation": "update_customer", "customer_id": change.key, "email": change.value}}], "tool_use"),
        ([{"type": "text", "text": "Updated.\nANSWER: done"}], "end_turn"),
    ])
    rollout = run_anthropic(env, task, client, "claude-haiku-5-5")
    assert rollout.episode.score.success
    assert client.requests[0]["tools"][0]["name"] == "crm" and client.requests[0]["system"].endswith(ANSWER_RULE)
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "t1" and not result["is_error"]
    assert rollout.usage[0]["input_tokens"] == 100 and rollout.messages[-1]["stop_reason"] == "end_turn"


def test_anthropic_loop_stops_at_the_turn_limit(env):
    task = make_task("lookup", 0, 0)
    call = [{"type": "tool_use", "id": "t", "name": "crm", "input": {"operation": "list_customers"}}]
    client = ScriptedAnthropic([(call, "tool_use")] * MAX_TURNS)
    rollout = run_anthropic(env, task, client, "claude-haiku-5-5")
    assert rollout.episode.truncated and rollout.episode.score.reward == 0.0
