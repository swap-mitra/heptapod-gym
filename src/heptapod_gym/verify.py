"""Verifier: scores an episode from backend state and the final answer, never the transcript.

    reward = 1[diff correct] * 1[no collateral] * 1[facts present] - 0.01 * n_invalid

Diff correct: every expected change is in the state diff. No collateral: nothing else changed.
Facts present: the reply ends with an `ANSWER:` line (env.ANSWER_RULE) that contains one
alternative of every fact, no forbidden value, and no world entity the task did not ask about,
within the line's length cap. A fact or forbidden value right after a negation ("not open",
"isn't closed") is not a claim, so it neither counts nor fails. Only that line is scored, so explanations above it are free and
stuffing the line fails (red-team pass, Dec 8). The episode must also stay within the turn limit
and make at least one valid tool call, so a guessed "not found" cannot win. Deterministic
Python, no model calls.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from heptapod_gym.task import Change, Task

if TYPE_CHECKING:
    from heptapod_gym.env import Episode

# ponytail: the answer line's cap is in characters; count policy tokens once the policy is chosen.
MAX_ANSWER_LINE_CHARS = 400
INVALID_CALL_PENALTY = 0.01
# Models write ids and numbers with typographic dashes; match them as ASCII hyphens.
DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})
# A value right after one of these words is denied, not stated (normalized text, see _text).
NEGATIONS = {"not", "no", "never", "neither", "nor", "non", "isn't", "isnt", "aren't", "wasn't", "won't", "cannot", "can't"}
# Trace inputs that name the record a write touches, per tool.
WRITES = {
    "crm": ("update_customer", "create_customer"),
    "ticketing": ("update_ticket", "create_ticket"),
    "inventory": ("adjust_stock",),
    # A credit note cannot be undone, so only voids can churn.
    "billing": ("void_invoice",),
}


@dataclass
class Score:
    reward: float
    success: bool
    missing_changes: list[Change]  # expected but absent
    collateral: list[Change]  # present but not expected
    missing_facts: list[tuple[str, ...]]
    forbidden_found: list[str]
    no_answer_line: bool
    answer_too_long: bool
    extra_entities: list[str]  # world entities on the answer line the task did not ask about
    no_valid_call: bool
    churn: bool  # a successful write whose record ended unchanged (written, then undone)
    # Ablation only: the share of expected changes and answer facts present, 0 on collateral, a
    # forbidden or extra value, an overlong line, no valid call or truncation, minus the invalid-
    # call penalty. Equals `reward` on success. Binary `reward` is what training uses by default.
    shaped: float = 0.0


def records(state: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Flatten the /_gym/state payloads into (system, key) -> fields. Billing (OOD episodes
    only): invoices without their lines, and credit notes without their free-text reason; both
    without their own id, which is the key (a new note is then just its invoice and amount)."""
    flat = {("crm", c["id"]): c for c in state["crm"]["customers"]}
    flat |= {("ticketing", t["ticket_no"]): t for t in state["ticketing"]["tickets"]}
    for number, part in state["inventory"]["parts"].items():
        flat[("inventory", number)] = {k: v for k, v in part.items() if k != "locations"}
        for location in part["locations"]:
            flat[("inventory", f"{number}@{location['warehouseCode']}")] = location
    if "billing" in state:
        flat |= {("billing", i["invoice_id"]): {k: v for k, v in i.items() if k not in ("invoice_id", "lines")} for i in state["billing"]["invoices"]}
        flat |= {("billing", n["credit_note_id"]): {k: v for k, v in n.items() if k not in ("credit_note_id", "reason")} for n in state["billing"]["credit_notes"]}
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
    line = answer_line(episode.final_answer)
    answer = _text(line or "")
    missing_facts = [alts for alts in task.answer_facts if not any(_states(answer, a) for a in alts)]
    forbidden = [v for v in task.answer_forbidden if _states(answer, v)]
    too_long = len(answer) > MAX_ANSWER_LINE_CHARS
    missing_changes = sorted(expected - changes, key=repr)
    collateral = sorted(changes - expected, key=repr)
    # What the line may name: the facts, anything in the instruction, and the records it writes.
    written = " ".join(part for c in task.expected_diff for part in c.key.split("@"))
    asked = _text(" ".join([task.instruction, written, *(a for alts in task.answer_facts for a in alts)]))
    extra = sorted(e for e in _entities(episode.state_before) if _contains(answer, e) and not _contains(asked, e))
    no_valid_call = episode.turns - episode.n_invalid < 1
    success = not (
        missing_changes or collateral or missing_facts or forbidden or line is None or too_long or extra or no_valid_call or episode.truncated
    )
    changed = {(c.system, c.key) for c in changes}
    churn = any(key not in changed for key in _written(episode.trace))
    guarded = collateral or forbidden or extra or too_long or no_valid_call or episode.truncated
    parts = len(expected) + len(task.answer_facts)
    done = len(expected) - len(missing_changes) + len(task.answer_facts) - len(missing_facts)
    shaped = 0.0 if guarded else done / max(parts, 1) - INVALID_CALL_PENALTY * episode.n_invalid
    return Score(
        reward=float(success) - INVALID_CALL_PENALTY * episode.n_invalid,
        success=success,
        missing_changes=missing_changes,
        collateral=collateral,
        missing_facts=missing_facts,
        forbidden_found=forbidden,
        no_answer_line=line is None,
        answer_too_long=too_long,
        extra_entities=extra,
        no_valid_call=no_valid_call,
        churn=churn,
        shaped=shaped,
    )


def answer_line(reply: str) -> str | None:
    """The text after the last line that starts with `ANSWER:` (markdown decoration allowed)."""
    found = None
    for raw in reply.splitlines():
        line = raw.strip().lstrip("*#>`_ ")
        if line[:7].casefold() == "answer:":
            found = line[7:].strip().strip("*`_ ")
    return found


def _entities(state: dict[str, Any]) -> set[str]:
    """Identifying values in a world: customer ids, names, emails and phones, ticket numbers,
    part numbers and warehouse codes, and billing invoice and credit note ids."""
    values = {v for c in state["crm"]["customers"] for v in (c["id"], c["name"], c["email"], c["phone"]) if v}
    values |= {t["ticket_no"] for t in state["ticketing"]["tickets"]}
    for number, part in state["inventory"]["parts"].items():
        values |= {number} | {loc["warehouseCode"] for loc in part["locations"]}
    if "billing" in state:
        values |= {i["invoice_id"] for i in state["billing"]["invoices"]} | {n["credit_note_id"] for n in state["billing"]["credit_notes"]}
    return values


def _normalized(change: Change) -> Change:
    value = change.value
    if isinstance(value, str):
        value = value.strip().casefold()
    elif isinstance(value, list):
        value = tuple(value)  # hashable; order kept, as the backends return it
    return Change(change.system, change.key, change.field, value)


def _text(text: str) -> str:
    # NFKC turns no-break and narrow spaces into plain ones.
    return " ".join(unicodedata.normalize("NFKC", text).translate(DASHES).casefold().replace("_", " ").split())


def _contains(answer: str, value: str) -> bool:
    """Whole-token match, so a fact "4" is not found inside "14"."""
    return re.search(_pattern(value), answer) is not None


def _states(answer: str, value: str) -> bool:
    """`_contains`, counting only mentions not right after a negation: "not open" does not state
    "open". A value that is itself a negation ("not found") still matches."""
    for match in re.finditer(_pattern(value), answer):
        before = answer[: match.start()].split()
        if not before or before[-1].replace("\u2019", "'").strip("(,;:-") not in NEGATIONS:
            return True
    return False


def _pattern(value: str) -> str:
    return rf"(?<!\w){re.escape(_text(value))}(?!\w)"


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
        elif step["tool"] == "billing" and "invoice_id" in args:
            keys.add(("billing", args["invoice_id"]))
        elif step["tool"] == "inventory":
            keys.add(("inventory", f"{args.get('partNumber')}@{args.get('warehouseCode')}"))
    return keys
