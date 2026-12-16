import copy

from heptapod_gym.env import Episode
from heptapod_gym.task import Change, Task
from heptapod_gym.verify import MAX_ANSWER_LINE_CHARS, answer_line, diff, score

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


def episode(state_after, answer="ANSWER: done", n_invalid=0, trace=()):
    return Episode("t", 0, BEFORE, state_after, answer, n_invalid + 1, n_invalid, False, list(trace))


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
    assert score(task, episode(BEFORE, "ANSWER: It has 4 units and is In_Progress.")).success
    assert not score(task, episode(BEFORE, "ANSWER: It has 14 units and is in progress.")).success


def test_forbidden_values_and_long_answers_score_0():
    task = Task("t", 0, "x", answer_facts=[("+1-555-0001",)], answer_forbidden=["+1-555-0002"])
    assert not score(task, episode(BEFORE, "ANSWER: +1-555-0001 or +1-555-0002")).success
    assert score(task, episode(BEFORE, "ANSWER: +1-555-0001 " + "x" * MAX_ANSWER_LINE_CHARS)).answer_too_long


def test_invalid_calls_are_penalized():
    task = Task("t", 0, "x", answer_facts=[("ok",)])
    assert score(task, episode(BEFORE, "ANSWER: ok", n_invalid=3)).reward == 1.0 - 0.03


def test_churn_flags_a_write_that_was_undone():
    write = {"tool": "crm", "input": {"operation": "update_customer", "customer_id": "C-1", "email": "a@b.example"}, "output": '{"success": true, "data": {}, "error": null}', "invalid": False}
    task = Task("t", 0, "x", answer_facts=[("ok",)])
    result = score(task, episode(BEFORE, "ANSWER: ok", trace=[write]))
    assert result.success and result.churn
    assert not score(Task("t", 0, "x", expected_diff=[EMAIL]), episode(after(email="new@x.example"), trace=[write])).churn


def test_truncated_episode_scores_0():
    # Spec: hitting the turn limit ends the episode with reward 0, so stalling never pays.
    task = Task("t", 0, "x", answer_facts=[("ok",)])
    truncated = Episode("t", 0, BEFORE, BEFORE, "ANSWER: ok", 20, 0, True, [])
    assert not score(task, truncated).success


def test_facts_match_through_unicode_dashes_and_spaces():
    # Found in the first model run: answers wrote ids with U+2011 non-breaking hyphens and
    # numbers with U+202F narrow no-break spaces, and correct answers scored 0.
    task = Task("t", 0, "x", answer_facts=[("C-3119",), ("+1-555-7909",), ("rivi nael",)])
    assert score(task, episode(BEFORE, "ANSWER: C‑3119 has +1‑555–7909 (Rivi Nael)")).success


def test_only_the_answer_line_is_scored():
    task = Task("t", 0, "x", answer_facts=[("+1-555-0001",)])
    # Prose may explain freely, naming other records; the fact must be on the line.
    assert score(task, episode(BEFORE, "Checked C-1 and T-1 (PU-100 at AAA-01).\n**ANSWER:** +1-555-0001")).success
    assert not score(task, episode(BEFORE, "The number is +1-555-0001.\nANSWER: see above")).success
    missing = score(task, episode(BEFORE, "The number is +1-555-0001."))
    assert missing.no_answer_line and not missing.success


def test_world_entities_on_the_line_must_be_asked_for():
    task = Task("t", 0, "Phone for Ana Bo?", answer_facts=[("+1-555-0001",)])
    assert score(task, episode(BEFORE, "ANSWER: Ana Bo, +1-555-0001")).success  # in the instruction
    hedged = score(task, episode(BEFORE, "ANSWER: +1-555-0001 (ticket T-1)"))
    assert not hedged.success and hedged.extra_entities == ["T-1"]
    # A write task's line may name the record it changed.
    write = Task("t", 0, "Update Ana's email.", expected_diff=[EMAIL])
    assert score(write, episode(after(email="new@x.example"), "ANSWER: updated C-1")).success


def test_answer_line_parsing():
    assert answer_line("text\n## Answer: T-1, T-2 ") == "T-1, T-2"
    assert answer_line("ANSWER: first\nANSWER: last") == "last"
    assert answer_line("no line here") is None


def test_a_negated_mention_does_not_state_the_fact():
    task = Task("t", 0, "What state is T-1 in?", answer_facts=[("open",)], answer_forbidden=["closed"])
    assert score(task, episode(BEFORE, "ANSWER: open")).success
    assert not score(task, episode(BEFORE, "ANSWER: not open")).success
    assert not score(task, episode(BEFORE, "ANSWER: it isn't open")).success
    # A negated forbidden value is not a claim either.
    assert score(task, episode(BEFORE, "ANSWER: open, not closed")).success


def test_negation_leaves_not_found_facts_alone():
    task = Task("t", 0, "Close the ticket for C-9", answer_facts=[("not found", "does not exist")])
    assert score(task, episode(BEFORE, "ANSWER: not found: C-9")).success
    assert score(task, episode(BEFORE, "ANSWER: C-9 does not exist")).success


def test_shaped_reward_credits_the_share_done_and_keeps_the_hard_guards():
    task = Task("t", 0, "Set C-1's email and say its phone", expected_diff=[EMAIL], answer_facts=[("+1-555-0001",)])
    assert score(task, episode(after(email="new@x.example"), "ANSWER: done")).shaped == 0.5
    assert score(task, episode(BEFORE, "ANSWER: +1-555-0001")).shaped == 0.5
    assert score(task, episode(after(email="new@x.example"), "ANSWER: +1-555-0001", n_invalid=1)).shaped == 1.0 - 0.01
    # Collateral and forbidden values zero it, as they zero the binary reward.
    assert score(task, episode(after(email="new@x.example", qty=9), "ANSWER: +1-555-0001")).shaped == 0.0
    forbidding = Task("t", 0, "x", expected_diff=[EMAIL], answer_facts=[("+1-555-0001",)], answer_forbidden=["ana@x.example"])
    assert score(forbidding, episode(after(email="new@x.example"), "ANSWER: ana@x.example")).shaped == 0.0
