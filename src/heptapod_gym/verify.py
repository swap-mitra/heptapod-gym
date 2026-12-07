"""Verifier: scores an episode from backend state and the final answer, never the transcript.

    reward = 1[diff correct] * 1[no collateral] * 1[facts present] - 0.01 * n_invalid

Diff correct: every expected change is in the state diff. No collateral: nothing else changed.
Facts present: the answer contains one alternative of every fact and no forbidden value, and is
not over the length cap. Deterministic Python, no model calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from heptapod_gym.task import Change, Task

if TYPE_CHECKING:
    from heptapod_gym.env import Episode

# ponytail: 300 policy tokens approximated as 1,200 characters; count tokens once the policy is chosen.
MAX_ANSWER_CHARS = 1200
INVALID_CALL_PENALTY = 0.01
# Trace inputs that name the record a write touches, per tool.
WRITES = {
    "crm": ("update_customer", "create_customer"),
    "ticketing": ("update_ticket", "create_ticket"),
    "inventory": ("adjust_stock",),
}


@dataclass
class Score:
    reward: float
    success: bool
    missing_changes: list[Change]  # expected but absent
    collateral: list[Change]  # present but not expected
    missing_facts: list[tuple[str, ...]]
    forbidden_found: list[str]
    answer_too_long: bool
    churn: bool  # a successful write whose record ended unchanged (written, then undone)


def records(state: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Flatten the three /_gym/state payloads into (system, key) -> fields."""
    flat = {("crm", c["id"]): c for c in state["crm"]["customers"]}
    flat |= {("ticketing", t["ticket_no"]): t for t in state["ticketing"]["tickets"]}
    for number, part in state["inventory"]["parts"].items():
        flat[("inventory", number)] = {k: v for k, v in part.items() if k != "locations"}
        for location in part["locations"]:
            flat[("inventory", f"{number}@{location['warehouseCode']}")] = location
    return flat


def diff(before: dict[str, Any], after: dict[str, Any]) -> set[Change]:
    """Every field whose value differs, with its value after. Removed records read as None."""
    old, new = records(before), records(after)
    changes = set()
    for key in old.keys() | new.keys():
        a, b = old.get(key, {}), new.get(key, {})
        for name in a.keys() | b.keys():
            if a.get(name) != b.get(name):
                changes.add(_normalized(Change(key[0], key[1], name, b.get(name))))
    return changes


def score(task: Task, episode: Episode) -> Score:
    changes = diff(episode.state_before, episode.state_after)
    expected = {_normalized(c) for c in task.expected_diff}
    answer = _text(episode.final_answer)
    missing_facts = [alts for alts in task.answer_facts if not any(_contains(answer, a) for a in alts)]
    forbidden = [v for v in task.answer_forbidden if _contains(answer, v)]
    too_long = len(episode.final_answer) > MAX_ANSWER_CHARS
    missing_changes = sorted(expected - changes, key=repr)
    collateral = sorted(changes - expected, key=repr)
    success = not (missing_changes or collateral or missing_facts or forbidden or too_long)
    changed = {(c.system, c.key) for c in changes}
    churn = any(key not in changed for key in _written(episode.trace))
    return Score(
        reward=float(success) - INVALID_CALL_PENALTY * episode.n_invalid,
        success=success,
        missing_changes=missing_changes,
        collateral=collateral,
        missing_facts=missing_facts,
        forbidden_found=forbidden,
        answer_too_long=too_long,
        churn=churn,
    )


def _normalized(change: Change) -> Change:
    value = change.value
    if isinstance(value, str):
        value = value.strip().casefold()
    elif isinstance(value, list):
        value = tuple(value)  # hashable; order kept, as the backends return it
    return Change(change.system, change.key, change.field, value)


def _text(text: str) -> str:
    return " ".join(text.casefold().replace("_", " ").split())


def _contains(answer: str, value: str) -> bool:
    """Whole-token match, so a fact "4" is not found inside "14"."""
    return re.search(rf"(?<!\w){re.escape(_text(value))}(?!\w)", answer) is not None


def _written(trace: list[dict[str, Any]]) -> set[tuple[str, str]]:
    keys = set()
    for step in trace:
        args = step["input"] or {}
        if args.get("operation") not in WRITES.get(step["tool"], ()) or not step["output"].startswith('{"success": true'):
            continue
        if step["tool"] == "crm" and "customer_id" in args:
            keys.add(("crm", args["customer_id"]))
        elif step["tool"] == "ticketing" and "ticket_no" in args:
            keys.add(("ticketing", args["ticket_no"]))
        elif step["tool"] == "inventory":
            keys.add(("inventory", f"{args.get('partNumber')}@{args.get('warehouseCode')}"))
    return keys
