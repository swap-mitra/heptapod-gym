"""The task an episode runs, and the state changes it expects."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Change:
    """One field of one backend record, as it must read after the episode.

    `key` is a CRM customer id, a ticket number, `PART@WAREHOUSE` for stock at one
    warehouse (whose field is `quantityOnHand`), or a billing invoice or credit note id."""

    system: str  # crm | ticketing | inventory | billing
    key: str
    field: str
    value: Any


@dataclass
class Task:
    id: str  # "<family>/<template>/<seed>"
    seed: int  # world seed
    instruction: str
    quirks: dict[str, int] = field(default_factory=dict)  # keys from env.QUIRKS
    family: str = "adhoc"
    tier: int = 0
    expected_diff: list[Change] = field(default_factory=list)  # exactly the changes that must happen
    # Each fact is a tuple of acceptable alternatives; the answer must contain one of each.
    answer_facts: list[tuple[str, ...]] = field(default_factory=list)
    answer_forbidden: list[str] = field(default_factory=list)  # values the answer must not contain
    ood: bool = False  # a billing task: the episode adds the held-out billing backend
