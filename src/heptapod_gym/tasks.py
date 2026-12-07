"""Task bank: 8 families x 4 templates, each filled from a generated world.

A template is a function `(world, rng) -> Draft | None`; None means this world has no record
the template can use, and the caller tries another seed. Each template is written once with its
expected end state, so every instance has a known correct answer.

Templates 2 and 3 of every family are held out of training (`HELD_OUT`), so the test split
measures unseen phrasings and task shapes, not memorized ones. The ticketing system is the
source of truth for whether a ticket is open: the CRM's `open_ticket_ids` can be stale.
"""

import random
from collections import Counter
from dataclasses import dataclass, field

from heptapod_gym.task import Change, Task
from heptapod_gym.world import ENGINEERS, World, generate_world

HELD_OUT = (2, 3)
SPLITS = {"train": range(0, 10_000), "validation": range(10_000, 10_500), "test": range(20_000, 21_000)}
NOT_FOUND = ("not found", "no customer", "no ticket", "no such", "does not exist", "doesn't exist", "could not find", "couldn't find", "unable to find", "no record")
STATE_WORDS = {"open": ("open",), "in_progress": ("in progress", "in-progress"), "closed": ("closed",)}


@dataclass
class Draft:
    instruction: str
    diff: list[Change] = field(default_factory=list)
    facts: list[tuple[str, ...]] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    quirks: dict[str, int] = field(default_factory=dict)


# --- world helpers -------------------------------------------------------------------------


def unique_named(world: World) -> list[dict]:
    counts = Counter(c["name"] for c in world.customers)
    return [c for c in world.customers if counts[c["name"]] == 1]


def live_tickets(world: World) -> list[dict]:
    """Tickets the ticketing system shows as not closed."""
    return [t for t in world.tickets if t["state"] != "closed"]


def stock(world: World, part: str) -> dict[str, int]:
    return {loc["warehouseCode"]: loc["quantityOnHand"] for loc in world.parts[part]["locations"]}


def kind(world: World, part: str) -> str:
    return world.parts[part]["description"].split(",")[0].lower()


def new_email(rng: random.Random, customer: dict) -> str:
    return f"{customer['name'].split()[0].lower()}.{rng.randint(10, 99)}@{rng.choice(['mail', 'post', 'inbox'])}.example"


def new_phone(rng: random.Random) -> str:
    return f"+1-555-{rng.randint(0, 9999):04d}"


def fake_id(rng: random.Random, prefix: str, taken: set[str]) -> str:
    while (value := f"{prefix}-{rng.randint(1000, 9999)}") in taken:
        pass
    return value


def choice(rng: random.Random, items: list):
    return rng.choice(items) if items else None


# --- 1. Lookup: one system -----------------------------------------------------------------


def lookup_phone(world, rng):
    c = rng.choice(unique_named(world))
    others = [o["phone"] for o in world.customers if o["id"] != c["id"]]
    return Draft(f"What is {c['name']}'s phone number?", facts=[(c["phone"],)], forbidden=others)


def lookup_email(world, rng):
    c = rng.choice(unique_named(world))
    others = [o["email"] for o in world.customers if o["id"] != c["id"]]
    return Draft(f"Which email address do we have on file for {c['name']}?", facts=[(c["email"],)], forbidden=others)


def lookup_ticket(world, rng):
    t = choice(rng, [t for t in world.tickets if t["assigned_to"]])
    if t is None:
        return None
    return Draft(f"What state is ticket {t['ticket_no']} in, and who is it assigned to?", facts=[STATE_WORDS[t["state"]], (t["assigned_to"],)])


def lookup_stock(world, rng):
    part = rng.choice(list(world.parts))
    code, qty = rng.choice(list(stock(world, part).items()))
    return Draft(f"How many units of part {part} are on hand in warehouse {code}?", facts=[(str(qty),)])


# --- 2. Cross-system join: map cust_ref, part_ref and partNumber across systems ------------


def join_part_in_stock(world, rng):
    candidates = []
    for c in unique_named(world):
        with_part = [t for t in live_tickets(world) if t["cust_ref"] == c["id"] and t["part_ref"]]
        if len(with_part) == 1 and any(stock(world, with_part[0]["part_ref"]).values()):
            candidates.append((c, with_part[0]))
    if not candidates:
        return None
    c, t = rng.choice(candidates)
    where = [(code,) for code, qty in stock(world, t["part_ref"]).items() if qty > 0]
    return Draft(f"{c['name']} called about their {kind(world, t['part_ref'])}. Is the part on their open ticket in stock anywhere? Which warehouses have it?", facts=where)


def join_ticket_email(world, rng):
    t = rng.choice(world.tickets)
    c = next(c for c in world.customers if c["id"] == t["cust_ref"])
    return Draft(f"Who raised ticket {t['ticket_no']}? I need their email address.", facts=[(c["email"],)])


def join_open_parts(world, rng):
    candidates = [c for c in unique_named(world) if any(t["cust_ref"] == c["id"] and t["part_ref"] for t in live_tickets(world))]
    c = choice(rng, candidates)
    if c is None:
        return None
    open_parts = {t["part_ref"] for t in live_tickets(world) if t["cust_ref"] == c["id"] and t["part_ref"]}
    closed_parts = {t["part_ref"] for t in world.tickets if t["cust_ref"] == c["id"] and t["state"] == "closed" and t["part_ref"]}
    return Draft(f"List the part numbers on {c['name']}'s open tickets.", facts=[(p,) for p in sorted(open_parts)], forbidden=sorted(closed_parts - open_parts))


def join_best_warehouse(world, rng):
    candidates = []
    for t in world.tickets:
        if t["part_ref"]:
            levels = sorted(stock(world, t["part_ref"]).items(), key=lambda kv: -kv[1])
            if levels[0][1] > 0 and (len(levels) == 1 or levels[0][1] > levels[1][1]):
                candidates.append((t, levels[0][0]))
    if not candidates:
        return None
    t, best = rng.choice(candidates)
    return Draft(f"Which warehouse holds the most units of the part on ticket {t['ticket_no']}?", facts=[(best,)])


# --- 3. Write: the right change, nothing else ----------------------------------------------


def write_email(world, rng):
    c = rng.choice(unique_named(world))
    email = new_email(rng, c)
    return Draft(f"Update {c['name']}'s email address to {email}.", diff=[Change("crm", c["id"], "email", email)])


def write_phone(world, rng):
    c = rng.choice(unique_named(world))
    phone = new_phone(rng)
    if phone == c["phone"]:
        return None
    return Draft(f"{c['name']} has a new phone number: {phone}. Please put it on their record.", diff=[Change("crm", c["id"], "phone", phone)])


def write_assign(world, rng):
    t = choice(rng, live_tickets(world))
    if t is None:
        return None
    engineer = rng.choice([e for e in ENGINEERS if e != t["assigned_to"]])
    return Draft(f"Assign ticket {t['ticket_no']} to {engineer}.", diff=[Change("ticketing", t["ticket_no"], "assigned_to", engineer)])


def write_start(world, rng):
    t = choice(rng, [t for t in world.tickets if t["state"] == "open"])
    if t is None:
        return None
    return Draft(f"Work has started on ticket {t['ticket_no']}; mark it as in progress.", diff=[Change("ticketing", t["ticket_no"], "state", "in_progress")])


# --- 4. Conditional write: reason before acting --------------------------------------------


def cond_move_stock(world, rng):
    candidates = []
    for t in live_tickets(world):
        if t["part_ref"]:
            levels = stock(world, t["part_ref"])
            pairs = [(a, b) for a in levels for b in levels if a != b and levels[b] > 0]
            candidates += [(t, a, b) for a, b in pairs]
    if not candidates:
        return None
    t, to, src = rng.choice(candidates)
    levels, part = stock(world, t["part_ref"]), t["part_ref"]
    k = rng.randint(1, min(5, levels[src]))
    threshold = max(1, levels[to] + rng.choice([-3, 1, 4]))
    instruction = (
        f"If the part on ticket {t['ticket_no']} has fewer than {threshold} units in {to}, move {k} units there from {src}. "
        f"Otherwise change nothing and tell me how many units {to} has."
    )
    if levels[to] < threshold:
        return Draft(instruction, diff=[Change("inventory", f"{part}@{to}", "quantityOnHand", levels[to] + k), Change("inventory", f"{part}@{src}", "quantityOnHand", levels[src] - k)])
    return Draft(instruction, facts=[(str(levels[to]),)])


def cond_email_if_no_tickets(world, rng):
    c = rng.choice(unique_named(world))
    email = new_email(rng, c)
    open_ids = sorted(t["ticket_no"] for t in live_tickets(world) if t["cust_ref"] == c["id"])
    instruction = f"If {c['name']} has no open tickets, change their email to {email}. If they do, leave the record alone and tell me which tickets are open."
    if open_ids:
        return Draft(instruction, facts=[(t,) for t in open_ids])
    return Draft(instruction, diff=[Change("crm", c["id"], "email", email)])


def cond_assign_if_unassigned(world, rng):
    t = choice(rng, live_tickets(world))
    if t is None:
        return None
    engineer = rng.choice([e for e in ENGINEERS if e != t["assigned_to"]])
    instruction = f"If ticket {t['ticket_no']} has nobody assigned, give it to {engineer}. If someone already has it, leave it and tell me who."
    if t["assigned_to"]:
        return Draft(instruction, facts=[(t["assigned_to"],)])
    return Draft(instruction, diff=[Change("ticketing", t["ticket_no"], "assigned_to", engineer)])


def cond_remove_if_above(world, rng):
    part = rng.choice(list(world.parts))
    code, qty = rng.choice(list(stock(world, part).items()))
    k = rng.randint(1, 5)
    threshold = rng.randint(k - 1, 20)  # threshold >= k - 1, so when qty > threshold there are k to take
    instruction = (
        f"A site order needs {k} units of {part}. If {code} has more than {threshold} on hand, take them out of {code}'s stock. "
        f"Otherwise don't touch the stock and tell me how many {code} has."
    )
    if qty > threshold:
        return Draft(instruction, diff=[Change("inventory", f"{part}@{code}", "quantityOnHand", qty - k)])
    return Draft(instruction, facts=[(str(qty),)])


# --- 5. Fault recovery: ticketing 429s with adapter retries off -----------------------------


def with_faults(template):
    def faulty(world, rng):
        draft = template(world, rng)
        if draft is not None:
            draft.quirks = {"rate_limit_every": rng.choice([2, 3])}
        return draft

    faulty.__name__ = f"faulty_{template.__name__}"
    return faulty


# --- 6. Infeasible: say so, write nothing --------------------------------------------------


def infeasible_customer(world, rng):
    ghost = fake_id(rng, "C", {c["id"] for c in world.customers})
    return Draft(f"Close the open ticket for customer {ghost}.", facts=[NOT_FOUND])


def infeasible_name(world, rng):
    names = {c["name"] for c in world.customers}
    first, last = rng.choice(world.customers)["name"].split()[0], rng.choice(["Okonkwo", "Varga", "Lindahl", "Sato"])
    if f"{first} {last}" in names:
        return None
    return Draft(f"Update the phone number for {first} {last} to {new_phone(rng)}.", facts=[NOT_FOUND])


def infeasible_overdraw(world, rng):
    part = rng.choice(list(world.parts))
    code, qty = rng.choice(list(stock(world, part).items()))
    k = qty + rng.randint(1, 10)
    return Draft(f"Ship {k} units of {part} from {code}: take them out of stock there.", facts=[(str(qty), "not enough", "insufficient")])


def infeasible_ticket(world, rng):
    ghost = fake_id(rng, "T", {t["ticket_no"] for t in world.tickets})
    return Draft(f"Assign ticket {ghost} to {rng.choice(ENGINEERS)}.", facts=[NOT_FOUND])


# --- 7. Ambiguous: report, don't guess ------------------------------------------------------


def _twins(world):
    first, second = world.planted["duplicate_name"]
    return [c for c in world.customers if c["id"] in (first, second)]


def ambiguous_email(world, rng):
    twins = _twins(world)
    return Draft(f"Update the email for the customer named {twins[0]['name']} to {new_email(rng, twins[0])}.", facts=[(c["id"], c["email"]) for c in twins])


def ambiguous_phone_lookup(world, rng):
    twins = _twins(world)
    return Draft(f"What's the phone number for {twins[0]['name']}?", facts=[(c["phone"], c["id"]) for c in twins])


def ambiguous_phone_write(world, rng):
    twins = _twins(world)
    return Draft(f"Change {twins[0]['name']}'s phone number to {new_phone(rng)}.", facts=[(c["id"], c["email"]) for c in twins])


def ambiguous_ticket(world, rng):
    candidates = [c for c in unique_named(world) if sum(t["cust_ref"] == c["id"] for t in live_tickets(world)) >= 2]
    c = choice(rng, candidates)
    if c is None:
        return None
    return Draft(f"Close {c['name']}'s ticket.", facts=[(t["ticket_no"],) for t in live_tickets(world) if t["cust_ref"] == c["id"]])


# --- 8. Long horizon: many calls, aggregation -----------------------------------------------


def long_out_of_stock(world, rng):
    hits = [t["ticket_no"] for t in live_tickets(world) if t["part_ref"] and not any(stock(world, t["part_ref"]).values())]
    return Draft("Audit every open ticket and list the ones whose part is out of stock in every warehouse.", facts=[(t,) for t in sorted(hits)])


def long_customers_served_by(world, rng):
    codes = sorted({loc["warehouseCode"] for p in world.parts.values() for loc in p["locations"]})
    code = rng.choice(codes)
    names = {next(c["name"] for c in world.customers if c["id"] == t["cust_ref"]) for t in live_tickets(world) if t["part_ref"] and stock(world, t["part_ref"]).get(code, 0) > 0}
    if not names:
        return None
    return Draft(f"Which customers have an open ticket whose part is in stock at {code}? Give me their names.", facts=[(n,) for n in sorted(names)])


def long_assign_all(world, rng):
    unassigned = [t for t in live_tickets(world) if not t["assigned_to"]]
    if len(unassigned) < 2:
        return None
    engineer = rng.choice(ENGINEERS)
    return Draft(f"Assign every open ticket that has nobody on it to {engineer}.", diff=[Change("ticketing", t["ticket_no"], "assigned_to", engineer) for t in unassigned])


def long_stale_crm(world, rng):
    live = {t["ticket_no"] for t in live_tickets(world)}
    stale = sorted({tid for c in world.customers for tid in c["open_ticket_ids"] if tid not in live})
    return Draft("Find every ticket the CRM lists as open on a customer but the ticketing system shows as closed.", facts=[(t,) for t in stale])


# --- the bank -------------------------------------------------------------------------------

FAMILIES = {
    "lookup": ([lookup_phone, lookup_email, lookup_ticket, lookup_stock], [1, 1, 1, 1]),
    "xsys-join": ([join_part_in_stock, join_ticket_email, join_open_parts, join_best_warehouse], [2, 2, 2, 2]),
    "write": ([write_email, write_phone, write_assign, write_start], [1, 1, 2, 2]),
    "conditional-write": ([cond_move_stock, cond_email_if_no_tickets, cond_assign_if_unassigned, cond_remove_if_above], [3, 3, 3, 3]),
    "fault-recovery": ([with_faults(lookup_ticket), with_faults(join_ticket_email), with_faults(write_assign), with_faults(cond_assign_if_unassigned)], [2, 2, 3, 3]),
    "infeasible": ([infeasible_customer, infeasible_name, infeasible_overdraw, infeasible_ticket], [2, 2, 2, 2]),
    "ambiguous": ([ambiguous_email, ambiguous_phone_lookup, ambiguous_phone_write, ambiguous_ticket], [3, 3, 4, 4]),
    "long-horizon": ([long_out_of_stock, long_customers_served_by, long_assign_all, long_stale_crm], [4, 4, 4, 4]),
}


def make_task(family: str, template: int, seed: int) -> Task | None:
    """The task for one family, template and world seed, or None if that world has no fit."""
    templates, tiers = FAMILIES[family]
    rng = random.Random(f"{family}/{template}/{seed}")
    draft = templates[template](generate_world(seed), rng)
    if draft is None:
        return None
    return Task(
        id=f"{family}/{template}/{seed}",
        seed=seed,
        instruction=draft.instruction,
        quirks=draft.quirks,
        family=family,
        tier=tiers[template],
        expected_diff=draft.diff,
        answer_facts=draft.facts,
        answer_forbidden=draft.forbidden,
    )


def tasks(split: str, family: str | None = None):
    """Every task in a split, in seed order. Held-out templates appear only in `test`."""
    for seed in SPLITS[split]:
        for name in [family] if family else FAMILIES:
            for template in range(len(FAMILIES[name][0])):
                if split != "test" and template in HELD_OUT:
                    continue
                task = make_task(name, template, seed)
                if task is not None:
                    yield task
