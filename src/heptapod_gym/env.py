"""HeptapodEnv: one task in one fresh world, framework-free so it can be tested without OpenEnv.

`reset(task)` generates the world from `task.seed`, starts the three Heptapod mocks on free
local ports with that world and the task's quirks, and returns what the model sees: Heptapod's
system prompt, the instruction and the tool schemas. `step()` routes one tool call through
Heptapod's `Registry`. `finish()` snapshots backend state and returns the episode record the
verifier scores.

Faults the model sees: ticketing 429s (adapter retries are off unless a task sets
`retry_attempts`), SOAP faults, 404s and bad arguments, all as failed `AdapterResult`s. Token
expiry and pagination stay absorbed by Heptapod, by design.
"""

import json
import os
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

import uvicorn
from adapters.crm import CrmAdapter
from adapters.inventory import InventoryAdapter
from adapters.ticketing import TicketingAdapter
from agent.runtime import SYSTEM
from core.adapter import AdapterResult
from core.registry import Registry
from mocks.crm_service import app as crm_mock
from mocks.inventory_service import app as inventory_mock
from mocks.ticketing_service import app as ticketing_mock

from heptapod_gym.world import generate_world

MAX_TURNS = 20
# ponytail: 2,000 tokens approximated as 8,000 characters; count with the policy tokenizer once one is chosen.
MAX_OBSERVATION_CHARS = 8000
QUIRKS = {"rate_limit_every", "token_ttl", "retry_attempts"}
# Throwaway fixture credentials, the same values as Heptapod's .env.example. Heptapod's auth
# layer reads secrets from env, so they are set there too.
CREDENTIALS = {
    "CRM_API_KEY": "crm-dev-key",
    "TICKETING_USER": "support",
    "TICKETING_PASSWORD": "ticketing-dev-pass",
    "INVENTORY_CLIENT_ID": "heptapod-agent",
    "INVENTORY_CLIENT_SECRET": "inventory-dev-secret",
}


@dataclass
class Task:
    """What reset needs. The verifier fields (expected_diff, forbidden, answer facts) arrive with
    the task bank."""

    id: str
    seed: int
    instruction: str
    quirks: dict[str, int] = field(default_factory=dict)  # keys from QUIRKS


@dataclass
class Observation:
    system: str
    instruction: str
    tools: list[dict[str, Any]]


@dataclass
class StepResult:
    content: str  # the AdapterResult as JSON, truncated with a marker if too long
    is_error: bool
    done: bool  # True once the turn limit is hit
    truncated: bool


@dataclass
class Episode:
    """Everything the verifier and the trace log need from one episode."""

    task_id: str
    seed: int
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    final_answer: str
    turns: int
    n_invalid: int  # bad JSON, unknown tool or unknown operation
    truncated: bool
    trace: list[dict[str, Any]]


class HeptapodEnv:
    def __init__(self) -> None:
        for name, value in CREDENTIALS.items():
            os.environ.setdefault(name, value)
        self._servers: list[uvicorn.Server] = []
        self._registry: Registry | None = None

    def reset(self, task: Task) -> Observation:
        unknown = set(task.quirks) - QUIRKS
        if unknown:
            raise ValueError(f"unknown quirks {sorted(unknown)}; expected some of {sorted(QUIRKS)}")
        self.close()
        world = generate_world(task.seed)
        self._urls = {
            "crm": self._serve(crm_mock.create_app(api_key=os.environ["CRM_API_KEY"], seed=world.customers, gym=True)),
            "ticketing": self._serve(ticketing_mock.create_app(
                username=os.environ["TICKETING_USER"],
                password=os.environ["TICKETING_PASSWORD"],
                rate_limit_every=task.quirks.get("rate_limit_every"),
                seed=world.tickets,
                gym=True,
            )),
            "inventory": self._serve(inventory_mock.create_app(
                client_id=os.environ["INVENTORY_CLIENT_ID"],
                client_secret=os.environ["INVENTORY_CLIENT_SECRET"],
                token_ttl=task.quirks.get("token_ttl"),
                seed=world.parts,
                gym=True,
            )),
        }
        self._registry = Registry([
            CrmAdapter(self._urls["crm"]),
            TicketingAdapter(self._urls["ticketing"], retry_attempts=task.quirks.get("retry_attempts", 1)),
            InventoryAdapter(self._urls["inventory"]),
        ])
        self._operations = {t["name"]: t["input_schema"]["properties"]["operation"]["enum"] for t in self._registry.tools()}
        self._task = task
        self._state_before = self._snapshot()
        self._turns, self._invalid, self._trace, self._done = 0, 0, [], False
        return Observation(system=SYSTEM, instruction=task.instruction, tools=self._registry.tools())

    def step(self, tool_name: str, tool_input: dict[str, Any] | str) -> StepResult:
        """Run one tool call. `tool_input` may be the model's raw argument string; bad JSON comes
        back as an error observation, as Heptapod's own runtime does."""
        if self._registry is None or self._done:
            raise RuntimeError("step() needs a reset() first, and none after the episode is done")
        if isinstance(tool_input, str):
            try:
                tool_input = json.loads(tool_input)
            except json.JSONDecodeError as exc:
                tool_input = exc
        if not isinstance(tool_input, dict):
            result = AdapterResult(False, error="tool input must be a JSON object")
            invalid = True
        else:
            result = self._registry.call(tool_name, tool_input)
            invalid = tool_input.get("operation") not in self._operations.get(tool_name, ())
        self._turns += 1
        self._invalid += invalid
        self._done = self._turns >= MAX_TURNS
        content = json.dumps(asdict(result))
        if len(content) > MAX_OBSERVATION_CHARS:
            content = content[:MAX_OBSERVATION_CHARS] + " [truncated]"
        self._trace.append({"tool": tool_name, "input": tool_input if isinstance(tool_input, dict) else None, "output": content, "invalid": invalid})
        return StepResult(content=content, is_error=not result.success, done=self._done, truncated=self._done)

    def finish(self, final_answer: str) -> Episode:
        """End the episode: snapshot every backend's state and stop the mocks. Scoring happens
        in the verifier, which reads this record."""
        if self._registry is None:
            raise RuntimeError("finish() needs a reset() first")
        episode = Episode(
            task_id=self._task.id,
            seed=self._task.seed,
            state_before=self._state_before,
            state_after=self._snapshot(),
            final_answer=final_answer,
            turns=self._turns,
            n_invalid=self._invalid,
            truncated=self._done,
            trace=self._trace,
        )
        self.close()
        return episode

    def close(self) -> None:
        # ponytail: servers are told to exit but not joined (a join costs ~0.1 s per server per reset).
        for server in self._servers:
            server.should_exit = True
        self._servers, self._registry = [], None

    def _serve(self, app) -> str:
        """Run an app on a free local port in a daemon thread; return its base URL."""
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("mock server failed to start")
            time.sleep(0.001)
        self._servers.append(server)
        return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

    def _snapshot(self) -> dict[str, Any]:
        state = {}
        for name, url in self._urls.items():
            with urllib.request.urlopen(f"{url}/_gym/state", timeout=10) as response:
                state[name] = json.load(response)
        return state
