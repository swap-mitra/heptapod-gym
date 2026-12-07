"""Week-0 spike: expose Heptapod's CRM adapter as an OpenEnv tool two ways and compare them.

Route A: MCPEnvironment, one FastMCP tool per Heptapod adapter (CallToolAction).
Route B: a plain Environment that handles ToolCallAction(tool_name, arguments) in step().

Throwaway. The findings go in the gym spec, then this file goes. Run: uv run python spike/tool_route.py
"""

import os
import statistics
import threading
import time
from dataclasses import asdict
from typing import Any

import uvicorn
from fastmcp import FastMCP
from fastmcp.tools.base import Tool as FastMcpTool
from fastmcp.tools.base import ToolResult
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction
from openenv.core.env_server.types import Action, Observation, State
from pydantic import PrivateAttr

from adapters.crm import CrmAdapter
from core.registry import Registry
from mocks.crm_service.app import create_app

API_KEY = "spike-key"
os.environ["CRM_API_KEY"] = API_KEY  # the auth layer reads secrets from env


def serve(app) -> tuple[str, uvicorn.Server]:
    """Same pattern as Heptapod's tests/conftest.py serve(): uvicorn on a free port, in a thread."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.001)
    return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", server


def fresh_registry() -> tuple[Registry, uvicorn.Server]:
    url, server = serve(create_app(api_key=API_KEY, gym=True))
    return Registry([CrmAdapter(base_url=url)]), server


# --- Route A: MCP -------------------------------------------------------------------------


class AdapterTool(FastMcpTool):
    """A FastMCP tool whose schema is the adapter's own JSON schema, not one built from type hints."""

    _registry: Registry = PrivateAttr()

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        result = self._registry.call(self.name, arguments)
        return ToolResult(structured_content=asdict(result), is_error=not result.success)


class McpHeptapodEnv(MCPEnvironment):
    def __init__(self, registry: Registry):
        mcp = FastMCP("heptapod")
        for spec in registry.tools():
            tool = AdapterTool(name=spec["name"], description=spec["description"], parameters=spec["input_schema"])
            tool._registry = registry
            mcp.add_tool(tool)
        super().__init__(mcp)
        self._state = State(episode_id="spike", step_count=0)

    def reset(self, seed=None, episode_id=None, **kwargs) -> Observation:
        return Observation()

    def _step_impl(self, action: Action, timeout_s=None, **kwargs) -> Observation:
        return Observation(metadata={"error": f"unsupported action {type(action).__name__}"})

    @property
    def state(self) -> State:
        return self._state


# --- Route B: plain ToolCallAction --------------------------------------------------------


class ToolCallAction(Action):
    tool_name: str
    arguments: dict[str, Any]


class ToolObservation(Observation):
    result: dict[str, Any]


class PlainHeptapodEnv(Environment):
    def __init__(self, registry: Registry):
        super().__init__()
        self.registry = registry
        self._state = State(episode_id="spike", step_count=0)

    def reset(self, seed=None, episode_id=None, **kwargs) -> Observation:
        return Observation(metadata={"tools": self.registry.tools()})

    def step(self, action: ToolCallAction, timeout_s=None, **kwargs) -> ToolObservation:
        self._state.step_count += 1
        return ToolObservation(result=asdict(self.registry.call(action.tool_name, action.arguments)))

    @property
    def state(self) -> State:
        return self._state


# --- Checks -------------------------------------------------------------------------------


def median_ms(fn, n: int = 50) -> float:
    times = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main() -> None:
    start = time.perf_counter()
    registry, server = fresh_registry()
    reset_ms = (time.perf_counter() - start) * 1000
    heptapod_schema = registry.tools()[0]["input_schema"]
    list_call = {"operation": "list_customers"}
    bad_call = {"operation": "get_customer"}  # missing customer_id: Heptapod returns failure as data

    a = McpHeptapodEnv(registry)
    listed = a.step(ListToolsAction())
    a_ok = a.step(CallToolAction(tool_name="crm", arguments=list_call))
    a_bad = a.step(CallToolAction(tool_name="crm", arguments=bad_call))

    b = PlainHeptapodEnv(registry)
    b_ok = b.step(ToolCallAction(tool_name="crm", arguments=list_call))
    b_bad = b.step(ToolCallAction(tool_name="crm", arguments=bad_call))

    print("reset (create_app + uvicorn + Registry):", f"{reset_ms:.1f} ms")
    print("A schema passes through unchanged:", listed.tools[0].input_schema == heptapod_schema)
    print("A ok result == B ok result:", a_ok.result.structured_content == b_ok.result)
    print("A failure:", a_bad.result, "|", a_bad.error)
    print("B failure:", b_bad.result)
    print("A median call:", f"{median_ms(lambda: a.step(CallToolAction(tool_name='crm', arguments=list_call))):.1f} ms")
    print("B median call:", f"{median_ms(lambda: b.step(ToolCallAction(tool_name='crm', arguments=list_call))):.1f} ms")
    server.should_exit = True


if __name__ == "__main__":
    main()
