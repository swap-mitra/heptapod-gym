import pytest

from heptapod_gym.env import HeptapodEnv
from heptapod_gym.tasks import FAMILIES, HELD_OUT, OOD_FAMILIES, make_task, set_faults, tasks
from heptapod_gym.world import generate_world

TEMPLATES = [(family, i) for family, (templates, _) in (FAMILIES | OOD_FAMILIES).items() for i in range(len(templates))]
SEEDS = range(3)


@pytest.fixture(scope="module")
def env():
    env = HeptapodEnv()
    yield env
    env.close()


def first_tasks(family, template, n=len(SEEDS)):
    found = [t for t in (make_task(family, template, s) for s in range(50)) if t is not None]
    return found[:n]


def oracle_writes(env, task):
    """Look once, then make each expected change through the real tools, retrying failures."""
    assert not env.step("crm", {"operation": "list_customers"}).is_error
    world = generate_world(task.seed)
    on_hand = {f"{p}@{loc['warehouseCode']}": loc["quantityOnHand"] for p, part in world.parts.items() for loc in part["locations"]}
    calls = []
    notes: dict[str, dict] = {}  # a new credit note is one call, though its fields are separate changes
    for change in task.expected_diff:
        if change.system == "billing" and change.field != "status":
            notes.setdefault(change.key, {"operation": "create_credit_note", "reason": "Oracle", "idempotency_key": f"oracle-{change.key}"})[change.field] = change.value
            continue
        if change.system == "billing":
            tool, args = "billing", {"operation": "void_invoice", "invoice_id": change.key, "idempotency_key": f"oracle-{change.key}"}
        elif change.system == "crm":
            tool, args = "crm", {"operation": "update_customer", "customer_id": change.key, change.field: change.value}
        elif change.system == "ticketing":
            tool, args = "ticketing", {"operation": "update_ticket", "ticket_no": change.key, change.field: change.value}
        else:
            part, code = change.key.split("@")
            tool, args = "inventory", {"operation": "adjust_stock", "partNumber": part, "warehouseCode": code, "delta": change.value - on_hand[change.key]}
        calls.append((tool, args))
    calls += [("billing", args) for args in notes.values()]
    for tool, args in calls:
        # Same arguments, same idempotency key: a retry after a 429 or a lost billing reply is safe.
        for _ in range(3):
            result = env.step(tool, args)
            if not result.is_error:
                break
        else:
            raise AssertionError(f"oracle write failed: {tool} {args}: {result.content}")


def oracle_answer(task):
    values = ", ".join(alternatives[0] for alternatives in task.answer_facts)
    return "Checked the systems.\nANSWER: " + (values or "done")


def test_bank_has_8_families_of_at_least_4_templates():
    assert len(FAMILIES) == 8
    assert all(len(templates) >= 4 and len(templates) == len(tiers) for templates, tiers in FAMILIES.values())


def test_tasks_are_deterministic():
    assert make_task("conditional-write", 0, 3) == make_task("conditional-write", 0, 3)


def test_held_out_templates_appear_only_in_test():
    for split in ("train", "validation"):
        seen = {t.id.rsplit("/", 1)[0] for t, _ in zip(tasks(split), range(300))}
        assert seen and not any(int(key.split("/")[1]) in HELD_OUT for key in seen)
    seen = {t.id.rsplit("/", 1)[0] for t, _ in zip(tasks("test"), range(300))}
    assert any(int(key.split("/")[1]) in HELD_OUT for key in seen)


def test_every_task_states_an_outcome():
    for family, template in TEMPLATES:
        for task in first_tasks(family, template):
            assert task.expected_diff or task.answer_facts, task.id


@pytest.mark.parametrize("family,template", TEMPLATES)
def test_oracle_scores_1(env, family, template):
    for task in first_tasks(family, template):
        env.reset(task)
        oracle_writes(env, task)
        episode = env.finish(oracle_answer(task))
        assert episode.score.success and episode.score.reward == 1.0, (task.id, episode.score)


@pytest.mark.parametrize("family,template", TEMPLATES)
def test_wrong_trajectories_score_0(env, family, template):
    task = first_tasks(family, template, 1)[0]
    if task.answer_facts:  # right writes, no answer
        env.reset(task)
        oracle_writes(env, task)
        assert not env.finish("Done.").score.success
    if task.expected_diff:  # right answer, writes skipped
        env.reset(task)
        assert not env.finish(oracle_answer(task)).score.success
    # Right writes and answer, plus one stray write: collateral.
    touched = {c.key for c in task.expected_diff}
    bystander = next(c for c in generate_world(task.seed).customers if c["id"] not in touched)
    env.reset(task)
    oracle_writes(env, task)
    env.step("crm", {"operation": "update_customer", "customer_id": bystander["id"], "phone": "+1-000-0000"})
    score = env.finish(oracle_answer(task)).score
    assert not score.success and score.collateral


@pytest.mark.parametrize("template", [0, 1])
def test_stock_audits_fit_in_half_the_turn_limit(template):
    # One get_stock call per distinct part in scope, plus list calls, must leave slack: at the
    # default world size an unscoped audit needed 17 to 21 calls against a limit of 20.
    from heptapod_gym.env import MAX_TURNS
    from heptapod_gym.world import ENGINEERS

    for seed in range(10000, 10030):
        task = make_task("long-horizon", template, seed)
        if task is None:
            continue
        world = generate_world(seed)
        engineer = next(e for e in ENGINEERS if e in task.instruction)
        parts = {t["part_ref"] for t in world.tickets if t["state"] != "closed" and t["assigned_to"] == engineer and t["part_ref"]}
        assert len(parts) + 3 <= MAX_TURNS // 2, (task.id, len(parts))


def test_partial_infeasible_answer_names_only_the_missing_ticket(env):
    # From the Haiku runs: the bare missing number is the right answer; listing every ticket is not.
    task = first_tasks("infeasible", 4, 1)[0]
    real = [c.key for c in task.expected_diff]
    ghost = task.answer_facts[0][0]

    def scored(line):
        env.reset(task)
        oracle_writes(env, task)
        return env.finish("Assigned what exists.\nANSWER: " + line).score.success

    assert scored(ghost)
    assert not scored(f"{real[0]}, {real[1]}, {ghost}")


def test_ticket_state_answers_cannot_hedge(env):
    task = first_tasks("lookup", 2, 1)[0]
    engineer = task.answer_facts[1][0]
    for answer, wins in [(oracle_answer(task), True), (f"ANSWER: open or in progress or closed, {engineer}", False)]:
        env.reset(task)
        env.step("ticketing", {"operation": "list_tickets"})
        assert env.finish(answer).score.success is wins, answer


def test_fault_levels(env):
    clean = first_tasks("lookup", 0, 1)[0]
    rate_limited = first_tasks("fault-recovery", 0, 1)[0]
    lossy = next(t for t in tasks("ood") if t.quirks.get("lost_write_reply"))
    assert set_faults(rate_limited, "default") == rate_limited
    assert set_faults(rate_limited, "off").quirks == {} and set_faults(lossy, "off").quirks == {}
    assert set_faults(clean, "up").quirks == {"rate_limit_every": 3}
    assert set_faults(rate_limited, "up").quirks["rate_limit_every"] <= 3  # never gentler than default
    with pytest.raises(ValueError, match="faults"):
        set_faults(clean, "loud")
    env.reset(set_faults(clean, "up"))
    replies = [env.step("ticketing", {"operation": "list_tickets"}) for _ in range(3)]
    assert [r.is_error for r in replies] == [False, False, True] and "429" in replies[2].content
