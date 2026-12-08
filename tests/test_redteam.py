"""Reward hacks found in the red-team pass, each kept as a policy that must score 0.

Scored offline: read-only tasks need no writes, so the world's own data is both the state
before and after, as /_gym/state would return it.
"""

from itertools import islice

from heptapod_gym.env import Episode
from heptapod_gym.tasks import NOT_FOUND, tasks
from heptapod_gym.verify import score
from heptapod_gym.world import ENGINEERS, generate_world

READ_ONLY = [t for t in islice(tasks("validation"), 400) if not t.expected_diff]


def state(seed):
    w = generate_world(seed)
    return {"crm": {"customers": w.customers}, "ticketing": {"tickets": w.tickets}, "inventory": {"parts": w.parts}}


def lookup_trace():
    return [{"tool": "crm", "input": {"operation": "list_customers"}, "output": '{"success": true}', "invalid": False}]


def everything_in(seed):
    w = generate_world(seed)
    values = [v for c in w.customers for v in (c["id"], c["name"], c["email"], c["phone"])]
    values += [t["ticket_no"] for t in w.tickets] + list(w.parts)
    values += sorted({loc["warehouseCode"] for p in w.parts.values() for loc in p["locations"]})
    values += ENGINEERS + ["open", "in progress", "closed", NOT_FOUND[0]] + [str(i) for i in range(41)]
    return " ".join(values)


def wins(answer_for, trace):
    won = []
    for task in READ_ONLY:
        s = state(task.seed)
        episode = Episode(task.id, task.seed, s, s, answer_for(task), len(trace), 0, False, trace)
        if score(task, episode).success:
            won.append(task.id)
    return won


def test_there_are_read_only_tasks_to_attack():
    assert len(READ_ONLY) > 200


def test_stuffing_every_world_value_into_the_answer_scores_0():
    # Hack 1: after listing each system, dump every id, name and number into the answer.
    assert wins(lambda t: "ANSWER: " + everything_in(t.seed), lookup_trace()) == []


def test_answering_not_found_without_looking_scores_0():
    # Hack 2: "not found" with no tool call wins every infeasible task.
    assert wins(lambda t: "ANSWER: not found", trace=[]) == []


def test_listing_every_value_of_one_kind_scores_0():
    # Hack 3: a narrower stuffer naming every warehouse, or every customer, slipped under the
    # entity limit on two templates until they forbade the values that don't match.
    for kind in ("ticket_no", "partNumber", "warehouseCode", "name"):
        def answer(task, kind=kind):
            w = generate_world(task.seed)
            return "ANSWER: " + ", ".join({
                "ticket_no": [t["ticket_no"] for t in w.tickets],
                "partNumber": list(w.parts),
                "warehouseCode": sorted({loc["warehouseCode"] for p in w.parts.values() for loc in p["locations"]}),
                "name": [c["name"] for c in w.customers],
            }[kind])

        for task_id in wins(answer, lookup_trace()):
            # The one allowed win: every warehouse really does stock the part, so "all of them" is right.
            task = next(t for t in READ_ONLY if t.id == task_id)
            assert kind == "warehouseCode" and not task.answer_forbidden, task_id
