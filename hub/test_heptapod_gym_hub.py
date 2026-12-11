import asyncio
import json
import threading
import time
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from heptapod_gym_hub import HeptapodConfig, HeptapodTaskset, OpenEnvEnv
from verifiers.v1.utils.loaders import environment_class, taskset_config_type

from heptapod_gym.server import app
from heptapod_gym.tasks import tasks

# The oracle episode `openenv validate` replays; tests/test_server.py keeps it scoring 1.0.
PROBE = json.loads((Path(__file__).parents[1] / "validation" / "runtime.json").read_text())


class ScriptedInteraction:
    """Stands in for verifiers' agent seat: replies with fixed actions and records what it was shown."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.shown = []
        self.rewards = {}
        self.trace = SimpleNamespace(record_reward=self.rewards.__setitem__, stop=lambda reason: None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def turn(self, prompt):
        self.shown.append(json.loads(prompt))
        return SimpleNamespace(terminated=False, last_reply=next(self.replies))


def play(base_url, task_id, replies):
    taskset = HeptapodTaskset(HeptapodConfig(id="heptapod-gym-hub", base_url=base_url, n=50))
    task = next(t for t in taskset.load() if t.data.name == task_id)
    interaction = ScriptedInteraction(replies)
    agents = SimpleNamespace(player=SimpleNamespace(interaction=lambda task: interaction))
    asyncio.run(OpenEnvEnv.run(None, task, agents))
    return interaction


def serve():
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    return server, f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"


def test_verifiers_resolves_the_package_by_hub_id():
    assert taskset_config_type("swap-mitra/heptapod-gym-hub") is HeptapodConfig
    assert environment_class("heptapod-gym-hub") is OpenEnvEnv


def test_tasks_match_the_gym_eval_order():
    loaded = list(HeptapodTaskset(HeptapodConfig(id="heptapod-gym-hub", split="test", n=30)).load())
    assert [t.data.name for t in loaded] == [t.id for t in islice(tasks("test"), 30)]
    assert all(t.data.reset == {"task_id": t.data.name} for t in loaded)


def test_oracle_episode_through_verifiers_scores_1_and_a_wrong_answer_0():
    task_id = PROBE["reset"]["options"]["task_id"]
    server, url = serve()
    try:
        oracle = play(url, task_id, [json.dumps(action) for action in PROBE["actions"]])
        first = oracle.shown[0]
        assert first["observation"]["task_id"] == task_id and "ANSWER:" in first["observation"]["system"]
        assert {"tool_name", "arguments", "answer"} <= set(first["action_schema"]["properties"])
        assert oracle.rewards == {"openenv_reward": 1.0}

        wrong = play(url, task_id, [json.dumps({"answer": "ANSWER: done"})])
        assert wrong.rewards == {"openenv_reward": 0.0}
    finally:
        server.should_exit = True
