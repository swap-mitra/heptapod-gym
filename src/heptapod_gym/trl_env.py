"""The TRL side of the environment: an `environment_factory` class, its reward function and a
prompt dataset, for `GRPOTrainer` (trl>=1.20, experimental API):

    trainer = GRPOTrainer(
        model=...,
        train_dataset=Dataset.from_list(dataset("train", 3000)),
        environment_factory=lambda: HeptapodToolEnv("http://localhost:8000"),
        reward_funcs=heptapod_reward,
        args=GRPOConfig(max_tool_calling_iterations=MAX_TURNS, ...),
    )

TRL makes one `HeptapodToolEnv` per rollout and calls `reset(**row)` with the dataset row, so each
rollout plays the row's task on its own session of a running Heptapod Gym server. Each public
method is a tool: `crm`, `ticketing` and `inventory` are generated from Heptapod's own adapter
schemas, so the policy sees in training the tool schemas models see in eval. The model's last
assistant message is the final answer; `heptapod_reward` sends it to the server, which scores the
episode. This module does not import TRL.
"""

import inspect
from itertools import islice
from typing import Any

from adapters.crm import CrmAdapter
from adapters.inventory import InventoryAdapter
from adapters.ticketing import TicketingAdapter
from agent.runtime import SYSTEM

from heptapod_gym.client import HeptapodClient
from heptapod_gym.env import ANSWER_RULE
from heptapod_gym.server import HeptapodAction
from heptapod_gym.task import Task
from heptapod_gym.tasks import SPLITS, allowed_templates, set_faults, task_by_id, tasks

ADAPTERS = (CrmAdapter, TicketingAdapter, InventoryAdapter)
JSON_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool}


class HeptapodToolEnv:
    """One rollout's session on a Heptapod Gym server. Tool methods are added below the class."""

    def __init__(self, base_url: str) -> None:
        self._client = HeptapodClient(base_url=base_url).sync()
        self._client.connect()
        self._result: Any = None  # the final observation, once the episode is over

    def reset(self, task_id: str, faults: str = "default", **row: Any) -> None:
        """Start the row's task at the row's fault level. Returns None: the row holds the prompt."""
        self._client.reset(task_id=task_id, faults=faults)
        self._result = None

    # No public close(): TRL turns every public method except reset and get_reward into a tool.
    def __enter__(self) -> "HeptapodToolEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self._client.close()

    def _call(self, tool: str, arguments: dict[str, Any]) -> str:
        if self._result is not None:
            return "episode is over: the turn limit was reached"
        result = self._client.step(HeptapodAction(tool_name=tool, arguments={k: v for k, v in arguments.items() if v is not None}))
        if result.done:  # the turn limit: the server has already scored the episode
            self._result = result.observation
        return result.observation.content

    def _finish(self, answer: str) -> Any:
        if self._result is None:
            self._result = self._client.step(HeptapodAction(answer=answer)).observation
        return self._result


def _tool_method(adapter: type) -> Any:
    """A method named after the adapter whose signature, type hints and Google-style docstring
    make `transformers.utils.get_json_schema` rebuild the adapter's JSON schema."""
    schema = adapter.input_schema
    required = schema.get("required", [])
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    annotations: dict[str, Any] = {"return": str}
    docs = []
    # Required parameters first, as Python requires.
    for name, prop in sorted(schema["properties"].items(), key=lambda item: item[0] not in required):
        annotations[name] = JSON_TYPES[prop["type"]]
        default = inspect.Parameter.empty if name in required else None
        params.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotations[name]))
        choices = f" (choices: {list(prop['enum'])!r})".replace("'", '"') if "enum" in prop else ""
        docs.append(f"    {name}: {prop.get('description') or name}{choices}")

    def method(self: HeptapodToolEnv, **arguments: Any) -> str:
        return self._call(adapter.name, arguments)

    method.__name__ = method.__qualname__ = adapter.name
    method.__signature__ = inspect.Signature(params, return_annotation=str)
    method.__annotations__ = annotations
    method.__doc__ = adapter.description.strip() + "\n\nArgs:\n" + "\n".join(docs) + "\n\nReturns:\n    The AdapterResult as JSON."
    return method


for _adapter in ADAPTERS:
    setattr(HeptapodToolEnv, _adapter.name, _tool_method(_adapter))


def heptapod_reward(completions: list[list[dict[str, Any]]], environments: list[HeptapodToolEnv], **kwargs: Any) -> list[float]:
    """GRPO reward: the verifier's reward for each rollout. The final answer is the last assistant
    message; a rollout that ends on a tool call (TRL's iteration cap) answers with nothing."""
    return [observation.reward for observation in _final(completions, environments)]


def heptapod_shaped_reward(completions: list[list[dict[str, Any]]], environments: list[HeptapodToolEnv], **kwargs: Any) -> list[float]:
    """The shaped-reward ablation: partial credit for the share of the task done (`Score.shaped`).
    Pass it instead of `heptapod_reward`, never with it."""
    return [observation.score["shaped"] for observation in _final(completions, environments)]


def _final(completions: list[list[dict[str, Any]]], environments: list[HeptapodToolEnv]) -> list[Any]:
    observations = []
    for completion, environment in zip(completions, environments, strict=True):
        last = completion[-1] if completion else {}
        answer = (last.get("content") or "") if last.get("role") == "assistant" else ""
        observations.append(environment._finish(answer if isinstance(answer, str) else ""))
    return observations


def dataset(split: str, n: int, faults: str = "default") -> list[dict[str, Any]]:
    """The first n tasks of a split as conversational GRPO rows: system prompt, instruction and
    the task id `reset` receives, plus the fault level unless it is the default (`off` trains
    the no-fault-injection ablation). Never `ood`: billing is held out of training, and this env's
    tools are the three training backends only."""
    if split == "ood":
        raise ValueError("the ood split is evaluation only; train on train")
    return [_row(task, faults) for task in islice(tasks(split), n)]


def dataset_of(task_ids: list[str], faults: str = "default") -> list[dict[str, Any]]:
    """The same rows for a chosen list of tasks (`train/pick_tasks.py`), in its order. ValueError
    for anything outside the train split, held-out templates included: training on it would make
    the evaluation worthless."""
    rows = []
    for task_id in task_ids:
        task = task_by_id(task_id)
        template = int(task_id.split("/")[1])
        if task.ood or task.seed not in SPLITS["train"] or template not in allowed_templates("train", task.family):
            raise ValueError(f"{task_id} is not a train task")
        rows.append(_row(task, faults))
    return rows


def _row(task: Task, faults: str) -> dict[str, Any]:
    set_faults(task, faults)  # rejects an unknown level before training starts
    row = {"prompt": [{"role": "system", "content": SYSTEM + ANSWER_RULE}, {"role": "user", "content": task.instruction}], "task_id": task.id}
    return row if faults == "default" else row | {"faults": faults}
