"""Heptapod Gym as a verifiers taskset, for Prime Intellect's Environments Hub.

verifiers ships an OpenEnv taskset that plays any OpenEnv server: each turn the model sees the
observation and the action schema as JSON and replies with an action, and the episode's reward is
the server's score. This module only supplies the task list, so a Hub run sees the same tasks, in
the same order, as the gym's own `eval/run.py`. Start the server first (`uv run server` in the gym
repo, or its Docker image), then point the taskset at it:

    vf-run heptapod-gym-hub --env.taskset.base-url http://localhost:8000 \
        --env.taskset.split validation --env.taskset.n 200 -m <model>

verifiers runs on Linux only.
"""

from collections.abc import Iterator
from itertools import islice
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.tasksets.openenv import OpenEnvConfig, OpenEnvData, OpenEnvEnv, OpenEnvTask

from heptapod_gym.tasks import tasks


class HeptapodConfig(OpenEnvConfig):
    base_url: str | None = "http://localhost:8000"
    """A running Heptapod Gym server."""
    split: Literal["train", "validation", "test", "ood"] = "validation"
    """Which split's tasks to play. Held-out templates appear only in `test`; `ood` is the billing
    set, the held-out fourth backend."""
    n: int = 200
    """How many tasks, taken in split order (every family per world seed)."""


class HeptapodTaskset(vf.Taskset[OpenEnvTask, HeptapodConfig]):
    def load(self) -> Iterator[OpenEnvTask]:
        config = self.config
        for task in islice(tasks(config.split), config.n):
            data = OpenEnvData(
                name=task.id, prompt=None, env=None, base_url=config.base_url,
                use_docker=False, provider_kwargs={}, reset={"task_id": task.id},
            )
            yield OpenEnvTask(data, config.task)


# verifiers takes the taskset and the env that runs it from `__all__`.
__all__ = ["HeptapodConfig", "HeptapodTaskset", "OpenEnvEnv"]
