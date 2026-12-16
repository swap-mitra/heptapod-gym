import json
import random

import pytest

from core import auth

from heptapod_gym.env import MAX_TURNS, HeptapodEnv, Task
from heptapod_gym.tasks import tasks
from heptapod_gym.world import generate_world


@pytest.fixture
def env():
    env = HeptapodEnv()
    yield env
    env.close()


def test_reset_serves_the_seeded_world(env):
    world = generate_world(3)
    observation = env.reset(Task(id="t/0", seed=3, instruction="Look up a customer."))
    assert observation.instruction == "Look up a customer."
    assert [tool["name"] for tool in observation.tools] == ["crm", "ticketing", "inventory"]

    customer = world.customers[2]
    result = env.step("crm", {"operation": "get_customer", "customer_id": customer["id"]})
    assert not result.is_error and json.loads(result.content)["data"]["name"] == customer["name"]


def test_finish_reports_state_before_and_after_a_write(env):
    world = generate_world(5)
    customer = world.customers[0]
    env.reset(Task(id="t/1", seed=5, instruction="Update an email."))
    env.step("crm", {"operation": "update_customer", "customer_id": customer["id"], "email": "new@x.example"})
    episode = env.finish("Done.")

    def email(state):
        return next(c["email"] for c in state["crm"]["customers"] if c["id"] == customer["id"])

    assert email(episode.state_before) == customer["email"]
    assert email(episode.state_after) == "new@x.example"
    assert set(episode.state_after) == {"crm", "ticketing", "inventory"}
    assert episode.turns == 1 and episode.n_invalid == 0 and not episode.truncated


def test_a_429_reaches_the_model_when_retries_are_off(env):
    env.reset(Task(id="t/2", seed=1, instruction="List tickets.", quirks={"rate_limit_every": 2}))
    results = [env.step("ticketing", {"operation": "list_tickets"}) for _ in range(4)]
    errors = [json.loads(r.content)["error"] for r in results if r.is_error]
    assert errors and all("429" in e for e in errors)


def test_invalid_calls_are_counted_and_returned_as_errors(env):
    env.reset(Task(id="t/3", seed=1, instruction="x"))
    for name, args in [("crm", "{not json"), ("nope", {"operation": "x"}), ("crm", {"operation": "drop_table"})]:
        assert env.step(name, args).is_error
    env.step("crm", {"operation": "get_customer"})  # missing argument: an error, but a valid call
    assert env.finish("").n_invalid == 3


def test_turn_limit_ends_the_episode(env):
    env.reset(Task(id="t/4", seed=1, instruction="x"))
    results = [env.step("crm", {"operation": "list_customers"}) for _ in range(MAX_TURNS)]
    assert results[-1].done and results[-1].truncated and not results[-2].done
    with pytest.raises(RuntimeError):
        env.step("crm", {"operation": "list_customers"})


def test_unknown_quirk_is_rejected(env):
    with pytest.raises(ValueError):
        env.reset(Task(id="t/5", seed=1, instruction="x", quirks={"page_size": 2}))


def random_episode(env: HeptapodEnv, seed: int) -> None:
    """A random policy over real ids from the world, including bad calls. Used by the smoke test
    and by the 1,000-episode exit check (`run_random_episodes`)."""
    rng = random.Random(seed)
    world = generate_world(seed)
    ids = {
        "customer_id": [c["id"] for c in world.customers] + ["C-0000"],
        "ticket_no": [t["ticket_no"] for t in world.tickets] + ["T-0000"],
        "partNumber": list(world.parts) + ["ZZ-000"],
        "warehouseCode": sorted({loc["warehouseCode"] for p in world.parts.values() for loc in p["locations"]}),
    }
    observation = env.reset(Task(id=f"random/{seed}", seed=seed, instruction="random", quirks={"rate_limit_every": rng.randint(2, 5)}))
    for _ in range(rng.randint(1, MAX_TURNS)):
        tool = rng.choice(observation.tools)
        args = {"operation": rng.choice(tool["input_schema"]["properties"]["operation"]["enum"] + ["bogus"])}
        for key in tool["input_schema"]["properties"]:
            if key in ids and rng.random() < 0.8:
                args[key] = rng.choice(ids[key])
        if "delta" in tool["input_schema"]["properties"]:
            args["delta"] = rng.randint(-5, 5)
        if env.step(tool["name"], args).done:
            break
    env.finish("random answer")


def run_random_episodes(n: int) -> None:
    env = HeptapodEnv()
    try:
        for seed in range(n):
            random_episode(env, seed)
    finally:
        env.close()


def test_random_episodes_run_without_errors():
    run_random_episodes(30)


def test_a_token_cached_for_a_reused_port_is_not_sent(env, monkeypatch):
    # Ports get reused across episodes. Simulate the worst case: right after each mock starts,
    # Heptapod's token cache already holds a token for its address that this server never issued.
    serve = HeptapodEnv._serve

    def serve_on_a_reused_port(self, app):
        url = serve(self, app)
        auth._tokens[(url + "/oauth/token", "heptapod-agent")] = ("issued-by-a-dead-server", float("inf"))
        return url

    monkeypatch.setattr(HeptapodEnv, "_serve", serve_on_a_reused_port)
    env.reset(next(t for t in tasks("ood")))
    assert not env.step("inventory", {"operation": "list_parts"}).is_error
    assert not env.step("billing", {"operation": "list_invoices"}).is_error
