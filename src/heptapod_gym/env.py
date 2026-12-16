"""HeptapodEnv: one task in one fresh world, framework-free so it can be tested without OpenEnv.

`reset(task)` generates the world from `task.seed`, starts the three Heptapod mocks on free
local ports with that world and the task's quirks (plus billing, the held-out fourth backend,
for OOD tasks only), and returns what the model sees: Heptapod's
system prompt, the instruction and the tool schemas. `step()` routes one tool call through
Heptapod's `Registry`. `finish()` snapshots backend state and returns the episode record the
verifier scores.

Faults the model sees: ticketing 429s (adapter retries are off unless a task sets
`retry_attempts`), SOAP faults, 404s and bad arguments, all as failed `AdapterResult`s; on OOD
tasks with `lost_write_reply`, a billing write that went through but answered 504. Token
expiry and pagination stay absorbed by Heptapod, by design.
"""

import json
import os
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

import uvicorn
from adapters.billing import BillingAdapter
from adapters.crm import CrmAdapter
from adapters.inventory import InventoryAdapter
from adapters.ticketing import TicketingAdapter
from agent.runtime import SYSTEM
from core import auth
from core.adapter import AdapterResult
from core.registry import Registry
from mocks.billing_service import app as billing_mock
from mocks.crm_service import app as crm_mock
from mocks.inventory_service import app as inventory_mock
from mocks.ticketing_service import app as ticketing_mock

from heptapod_gym.task import Task
from heptapod_gym.verify import Score, score
from heptapod_gym.world import generate_world

MAX_TURNS = 20
# ponytail: 2,000 tokens approximated as 8,000 characters; count with the policy tokenizer once one is chosen.
MAX_OBSERVATION_CHARS = 8000
# Added to Heptapod's system prompt. The verifier scores only this line (verify.answer_line),
# so the model is told the format and the precision rule up front.
ANSWER_RULE = (
    " End your final reply with one line that starts with `ANSWER:` and gives only the values the "
    "task asks for (ids, names, numbers or codes), comma-separated, and nothing the task did not ask "
    "about; explanations go above that line. If you only made changes, write `ANSWER: done`. If "
    "something the task refers to does not exist, write `ANSWER: not found` with the id or name. If "
    "it cannot be done for another reason, give the reason in a few words. If the request is "
    "ambiguous, change nothing and list every candidate id."
)
QUIRKS = {"rate_limit_every", "token_ttl", "retry_attempts", "lost_write_reply"}
# Throwaway fixture credentials, the same values as Heptapod's .env.example. Heptapod's auth
# layer reads secrets from env, so they are set there too.
CREDENTIALS = {
    "CRM_API_KEY": "crm-dev-key",
    "TICKETING_USER": "support",
    "TICKETING_PASSWORD": "ticketing-dev-pass",
    "INVENTORY_CLIENT_ID": "heptapod-agent",
    "INVENTORY_CLIENT_SECRET": "inventory-dev-secret",
    "BILLING_CLIENT_ID": "heptapod-agent",
    "BILLING_CLIENT_SECRET": "billing-dev-secret",
}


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
    score: Score | None = None  # set by finish()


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
                seed=world.served_tickets(),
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
        adapters = [
            CrmAdapter(self._urls["crm"]),
            TicketingAdapter(self._urls["ticketing"], retry_attempts=task.quirks.get("retry_attempts", 1)),
            InventoryAdapter(self._urls["inventory"]),
        ]
        if task.ood:
            app = billing_mock.create_app(
                client_id=os.environ["BILLING_CLIENT_ID"], client_secret=os.environ["BILLING_CLIENT_SECRET"], seed=world.billing, gym=True,
            )
            self._urls["billing"] = self._serve(lose_first_write_reply(app) if task.quirks.get("lost_write_reply") else app)
            adapters.append(BillingAdapter(self._urls["billing"]))
        forget_tokens(self._urls.values())
        self._registry = Registry(adapters)
        self._operations = {t["name"]: t["input_schema"]["properties"]["operation"]["enum"] for t in self._registry.tools()}
        self._task = task
        self._state_before = self._snapshot()
        self._turns, self._invalid, self._trace, self._done = 0, 0, [], False
        return Observation(system=SYSTEM + ANSWER_RULE, instruction=task.instruction, tools=self._registry.tools())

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
        """End the episode: snapshot every backend's state, stop the mocks, and score the
        episode against the task (`Episode.score`)."""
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
        episode.score = score(self._task, episode)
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


def forget_tokens(urls) -> None:
    """Drop OAuth2 tokens Heptapod's auth layer cached for these mock addresses. A new mock can
    get a port an earlier episode's mock used, and that server's token is still cached (Heptapod
    keys the cache by token URL); sent to the new server it is a 401 on every call. No live server
    shares a port, so anything cached for one came from a dead server.
    ponytail: uses Heptapod's private `core.auth._tokens`, as its own tests do; switch to a public
    hook if Heptapod adds one."""
    token_urls = {url + "/oauth/token" for url in urls}
    for key in list(auth._tokens):  # list(): other sessions' threads may add tokens meanwhile
        if key[0] in token_urls:
            auth._tokens.pop(key, None)


def lose_first_write_reply(app):
    """Wrap the billing mock so its first successful write is applied but answered with a 504,
    as a gateway that timed out after the backend committed. Only a retry with the same
    idempotency key is safe; a new key writes twice. Gym-side: Heptapod's mock is unchanged."""
    lost = False

    async def wrapped(scope, receive, send):
        nonlocal lost
        if lost or scope["type"] != "http" or scope["method"] != "POST" or scope["path"] == "/oauth/token":
            return await app(scope, receive, send)
        held = []

        async def hold(message):
            held.append(message)

        await app(scope, receive, hold)
        if held[0]["status"] >= 400:
            for message in held:
                await send(message)
            return
        lost = True
        await send({"type": "http.response.start", "status": 504, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"detail": "gateway timeout"}'})

    return wrapped
