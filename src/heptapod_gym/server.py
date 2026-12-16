"""HeptapodEnv as an OpenEnv environment: models, the Environment subclass and the server app.

One OpenEnv session is one episode. `reset(task_id=...)` or `reset(split=..., seed=...)` picks a
task and returns the system prompt, instruction and tool schemas. Each step is either a tool call
(`HeptapodAction(tool_name, arguments)`), answered with the tool result as data, or the final
answer (`HeptapodAction(answer=...)`), which ends the episode with the verifier's reward and score
breakdown. Hitting the turn limit ends and scores the episode too (reward 0, truncated).

Run locally with `uv run server` (or `python -m heptapod_gym.server`); the Space uses the same app.
"""

from dataclasses import asdict
from typing import Any
from uuid import uuid4

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field, model_validator

from heptapod_gym.env import Episode, HeptapodEnv
from heptapod_gym.tasks import sample_task, set_faults, task_by_id

# Each session owns its own mock stack on free ports and shares nothing mutable with others.
MAX_CONCURRENT_ENVS = 64


class HeptapodAction(Action):
    """A tool call, or the final answer that ends the episode: exactly one of the two."""

    tool_name: str | None = Field(default=None, description="crm, ticketing or inventory")
    arguments: dict[str, Any] | str = Field(default_factory=dict, description="tool input; a raw JSON string is parsed, bad JSON comes back as an error")
    answer: str | None = Field(default=None, description="final reply; it must end with an 'ANSWER:' line")

    @model_validator(mode="after")
    def _one_kind(self) -> "HeptapodAction":
        if (self.tool_name is None) == (self.answer is None):
            raise ValueError("give either tool_name (a tool call) or answer (the final reply), not both or neither")
        return self


class HeptapodObservation(Observation):
    task_id: str = ""
    system: str = Field(default="", description="system prompt, on reset only")
    instruction: str = Field(default="", description="the task, on reset only")
    tools: list[dict[str, Any]] = Field(default_factory=list, description="tool schemas, on reset only")
    content: str = Field(default="", description="tool result as JSON, or an error message")
    is_error: bool = False
    score: dict[str, Any] | None = Field(default=None, description="verifier breakdown, once the episode is done")


class HeptapodState(State):
    task_id: str | None = None


class HeptapodEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self._env = HeptapodEnv()
        self._state = HeptapodState()
        self._done = True

    def reset(
        self, seed: int | None = None, episode_id: str | None = None, task_id: str | None = None, split: str = "train", faults: str = "default", **kwargs: Any
    ) -> HeptapodObservation:
        """Start an episode on `task_id`, or on a task sampled from `split` by `seed`, at a fault
        level (`tasks.set_faults`: off, default or up)."""
        task = set_faults(task_by_id(task_id) if task_id else sample_task(split, seed), faults)
        observation = self._env.reset(task)
        self._state = HeptapodState(episode_id=episode_id or str(uuid4()), step_count=0, task_id=task.id)
        self._done = False
        return HeptapodObservation(task_id=task.id, system=observation.system, instruction=observation.instruction, tools=observation.tools, reward=0.0)

    def step(self, action: HeptapodAction, timeout_s: float | None = None, **kwargs: Any) -> HeptapodObservation:
        if self._done:
            return HeptapodObservation(task_id=self._state.task_id or "", content="episode is over; call reset()", is_error=True, done=True)
        self._state.step_count += 1
        if action.answer is not None:
            return self._finish(action.answer)
        result = self._env.step(action.tool_name, action.arguments)
        if result.done:  # turn limit: the episode ends unanswered and scores 0
            return self._finish("", content=result.content, is_error=result.is_error)
        return HeptapodObservation(task_id=self._state.task_id, content=result.content, is_error=result.is_error, reward=0.0)

    @property
    def state(self) -> HeptapodState:
        return self._state

    def close(self) -> None:
        self._env.close()

    def _finish(self, answer: str, content: str = "", is_error: bool = False) -> HeptapodObservation:
        episode: Episode = self._env.finish(answer)
        self._done = True
        score = asdict(episode.score) | {"turns": episode.turns, "n_invalid": episode.n_invalid, "truncated": episode.truncated}
        return HeptapodObservation(task_id=episode.task_id, content=content, is_error=is_error, score=score, reward=episode.score.reward, done=True)


app = create_app(HeptapodEnvironment, HeptapodAction, HeptapodObservation, env_name="heptapod_gym", max_concurrent_envs=MAX_CONCURRENT_ENVS)


def main() -> None:
    """`uv run server [--host H] [--port P]`."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve Heptapod Gym as an OpenEnv environment.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
