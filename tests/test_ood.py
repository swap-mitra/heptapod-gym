import hashlib
import json
from dataclasses import asdict
from itertools import islice

import pytest

from heptapod_gym.env import HeptapodEnv
from heptapod_gym.tasks import FAMILIES, OOD_FAMILIES, make_task, sample_task, task_by_id, tasks
from heptapod_gym.world import generate_world
from tests.test_tasks import first_tasks, oracle_answer, oracle_writes


@pytest.fixture(scope="module")
def env():
    env = HeptapodEnv()
    yield env
    env.close()


def test_billing_leaves_existing_worlds_and_tasks_unchanged():
    # Pins worlds and the first test tasks, taken before billing existed, so baselines and splits
    # cannot move by accident. Change a hash only with a deliberate task change; last one:
    # 2026-12-16, the ticket-state lookup (lookup/2, fault-recovery/0) forbids the other states.
    fields = ("customers", "tickets", "parts", "planted", "lowercase_refs")
    worlds = [{k: asdict(generate_world(s))[k] for k in fields} for s in (0, 10000, 20000)]
    assert hashlib.sha256(json.dumps(worlds, sort_keys=True).encode()).hexdigest() == "f70985b8492952b1e7774a35c83068ee2cb0eb6a33c6c7b534660fd6e1fd1434"
    task_fields = ("id", "seed", "instruction", "quirks", "family", "tier", "expected_diff", "answer_facts", "answer_forbidden")
    first = [{k: asdict(t)[k] for k in task_fields} for t in islice(tasks("test"), 60)]
    assert hashlib.sha256(json.dumps(first, sort_keys=True, default=str).encode()).hexdigest() == "1e3f713d2db6d95908a6b6ab8ae1cee353a50c6ba9ebba15af6ec9a45204d043"


def test_billing_world_links_to_customers_and_parts():
    world = generate_world(30000)
    invoices, notes = world.billing["invoices"], world.billing["credit_notes"]
    assert invoices and notes
    customers = {c["id"] for c in world.customers}
    for invoice in invoices:
        assert invoice["account_id"] in customers and invoice["status"] in ("open", "paid", "void")
        for line in invoice["lines"]:
            assert line["unit_price_minor"] == round(float(world.parts[line["sku"]]["unitPriceUsd"]) * 100)
    assert [n["credit_note_id"] for n in notes] == [f"CN-{3001 + i}" for i in range(len(notes))]
    assert generate_world(30000).billing == world.billing


def test_billing_tasks_appear_only_in_the_ood_split():
    ood = list(islice(tasks("ood"), 200))
    assert ood and {t.family for t in ood} == set(OOD_FAMILIES) and all(t.ood for t in ood)
    for split in ("train", "validation", "test"):
        assert not any(t.ood or t.family in OOD_FAMILIES for t in islice(tasks(split), 300))
    assert sample_task("ood", 0).ood and not sample_task("train", 0).ood
    assert task_by_id(ood[0].id) == ood[0]
    assert not set(OOD_FAMILIES) & set(FAMILIES)


def test_only_ood_episodes_get_the_billing_tool(env):
    assert {t["name"] for t in env.reset(make_task("write", 0, 0)).tools} == {"crm", "ticketing", "inventory"}
    assert {t["name"] for t in env.reset(next(tasks("ood"))).tools} == {"crm", "ticketing", "inventory", "billing"}


def credit_task():
    return first_tasks("billing-fault", 0, 1)[0]


def test_lost_reply_retried_with_the_same_key_credits_once(env):
    task = credit_task()
    env.reset(task)
    oracle_writes(env, task)  # first attempt gets the 504, the same-key retry replays the note
    assert env.finish(oracle_answer(task)).score.success


def test_lost_reply_retried_with_a_new_key_credits_twice_and_fails(env):
    task = credit_task()
    note = next(c for c in task.expected_diff if c.field == "invoice_id")
    amount = next(c.value for c in task.expected_diff if c.field == "amount_minor")
    env.reset(task)
    args = {"operation": "create_credit_note", "invoice_id": note.value, "amount_minor": amount, "reason": "Goodwill"}
    lost = env.step("billing", {**args, "idempotency_key": "first"})
    assert lost.is_error and "504" in lost.content
    assert not env.step("billing", {**args, "idempotency_key": "second"}).is_error
    score = env.finish(oracle_answer(task)).score
    assert not score.success and score.collateral


def test_dollar_answers_accept_both_formats():
    task = next(t for t in islice(tasks("ood"), 200) if t.id.startswith("billing-lookup/0/"))
    (alternatives,) = task.answer_facts
    assert any("." in a for a in alternatives) and all(a.replace(",", "").replace(".", "").isdigit() for a in alternatives)
