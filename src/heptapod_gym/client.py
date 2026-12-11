"""Typed OpenEnv client for a running Heptapod Gym server (local, Docker or a Hugging Face Space).

    with HeptapodClient(base_url="http://localhost:8000").sync() as env:
        obs = env.reset(task_id="lookup/0/10000").observation
        result = env.step(HeptapodAction(tool_name="crm", arguments={"operation": "list_customers"}))
        result = env.step(HeptapodAction(answer="...\\nANSWER: +1-555-0100"))
        result.reward, result.observation.score
"""

from typing import Any

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from heptapod_gym.server import HeptapodAction, HeptapodObservation, HeptapodState


class HeptapodClient(EnvClient[HeptapodAction, HeptapodObservation, HeptapodState]):
    def _step_payload(self, action: HeptapodAction) -> dict[str, Any]:
        return action.model_dump(exclude={"metadata"}, exclude_none=True)

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[HeptapodObservation]:
        observation = HeptapodObservation(**payload.get("observation", {}), done=payload.get("done", False), reward=payload.get("reward"))
        return StepResult(observation=observation, reward=payload.get("reward"), done=payload.get("done", False))

    def _parse_state(self, payload: dict[str, Any]) -> HeptapodState:
        return HeptapodState(**payload)
