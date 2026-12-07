import copy

from heptapod_gym.env import Episode
from heptapod_gym.task import Change, Task
from heptapod_gym.verify import MAX_ANSWER_CHARS, diff, score

BEFORE = {
    "crm": {"customers": [{"id": "C-1", "name": "Ana Bo", "email": "ana@x.example", "phone": "+1-555-0001", "open_ticket_ids": ["T-1"]}]},
    "ticketing": {"tickets": [{"ticket_no": "T-1", "cust_ref": "C-1", "summary": "Pump", "part_ref": "PU-100", "state": "open", "assigned_to": None, "opened_at": "2026-01-01"}]},
    "inventory": {"parts": {"PU-100": {"description": "Pump", "unitPriceUsd": "10.00", "locations": [{"warehouseCode": "AAA-01", "binLocation": "A-01-1", "quantityOnHand": 14}]}}},
}


def after(**edits):
    state = copy.deepcopy(BEFORE)
    if "email" in edits:
        state["crm"]["customers"][0]["email"] = edits["email"]
    if "qty" in edits:
        state["inventory"]["parts"]["PU-100"]["locations"][0]["quantityOnHand"] = edits["qty"]
    if "assigned_to" in edits:
        state["ticketing"]["tickets"][0]["assigned_to"] = edits["assigned_to"]
    return state


def episode(state_after, answer="", n_invalid=0, trace=()):
    return Episode("t", 0, BEFORE, state_after, answer, 1, n_invalid, False, list(trace))


EMAIL = Change("crm", "C-1", "email", "new@x.example")


def test_diff_lists_changed_fields_by_record():
    assert diff(BEFORE, after(email="new@x.example", qty=9)) == {EMAIL, Change("inventory", "PU-100@AAA-01", "quantityOnHand", 9)}
    assert diff(BEFORE, BEFORE) == set()


def test_expected_change_scores_1_with_normalized_values():
    task = Task("t", 0, "x", expected_diff=[Change("crm", "C-1", "email", " New@X.example ")])
    assert score(task, episode(after(email="new@x.example"))).reward == 1.0


def test_missing_change_and_collateral_score_0():
    task = Task("t", 0, "x", expected_diff=[EMAIL])
    missing = score(task, episode(BEFORE))
    assert not missing.success and missing.missing_changes == [EMAIL]
    extra = score(task, episode(after(email="new@x.example", assigned_to="r.ito")))
    assert not extra.success and extra.collateral == [Change("ticketing", "T-1", "assigned_to", "r.ito")]


def test_facts_match_whole_tokens_and_any_alternative():
    task = Task("t", 0, "x", answer_facts=[("4",), ("in progress", "in-progress")])
    assert score(task, episode(BEFORE, "It has 4 units and is In_Progress.")).success
    assert not score(task, episode(BEFORE, "It has 14 units and is in progress.")).success


def test_forbidden_values_and_long_answers_score_0():
    task = Task("t", 0, "x", answer_facts=[("+1-555-0001",)], answer_forbidden=["+1-555-0002"])
    assert not score(task, episode(BEFORE, "+1-555-0001 or +1-555-0002")).success
    assert score(task, episode(BEFORE, "+1-555-0001 " + "x" * MAX_ANSWER_CHARS)).answer_too_long


def test_invalid_calls_are_penalized():
    task = Task("t", 0, "x", answer_facts=[("ok",)])
    assert score(task, episode(BEFORE, "ok", n_invalid=3)).reward == 1.0 - 0.03


def test_churn_flags_a_write_that_was_undone():
    write = {"tool": "crm", "input": {"operation": "update_customer", "customer_id": "C-1", "email": "a@b.example"}, "output": '{"success": true, "data": {}, "error": null}', "invalid": False}
    task = Task("t", 0, "x", answer_facts=[("ok",)])
    result = score(task, episode(BEFORE, "ok", trace=[write]))
    assert result.success and result.churn
    assert not score(Task("t", 0, "x", expected_diff=[EMAIL]), episode(after(email="new@x.example"), trace=[write])).churn
