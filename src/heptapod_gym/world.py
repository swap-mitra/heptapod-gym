"""World generator: one RNG seed gives consistent seed data for every Heptapod mock.

The result plugs straight into each mock's `create_app(seed=...)`: CRM customers, ticketing rows,
inventory parts and billing invoices, in the shapes those modules' `SEED` constants use. Billing
is the held-out OOD backend: it comes from its own RNG after the rest, so adding it left every
other part of every world unchanged. Every world also carries
planted hard cases (see `World.planted`) so tasks can target them.

Names, companies and part numbers are built from syllables by the world RNG, never taken from a
public dataset, so test worlds cannot leak into pretraining data and no real person appears.
"""

import random
from dataclasses import dataclass, field

SYLLABLES = ["ka", "ri", "mo", "len", "da", "vi", "sor", "tan", "el", "bru", "chi", "na", "o", "pel", "zu", "ver", "ash", "lo", "mir", "ten"]
EQUIPMENT = [
    ("Bilge pump", "pump"),
    ("Conveyor belt", "belt"),
    ("Hydraulic filter cartridge", "filter"),
    ("Plate heat exchanger", "heat exchanger"),
    ("Inverter", "inverter"),
    ("Inductive proximity sensor", "sensor"),
    ("Gear motor", "motor"),
    ("Pressure relief valve", "valve"),
]
PROBLEMS = ["{} cycling continuously", "{} making a grinding noise", "{} arrived damaged", "{} not starting", "{} leaking", "Replacement {} requested"]
ENGINEERS = ["m.haas", "r.ito", "k.adeyemi", "s.novak"]
STATES = ["open", "open", "in_progress", "closed"]
INVOICE_STATES = ["open", "open", "open", "paid", "paid", "void"]
CREDIT_REASONS = ["Damaged on arrival", "Late delivery", "Billing error", "Goodwill gesture"]


@dataclass
class World:
    """Seed data for the mocks plus pointers to the planted hard cases."""

    customers: list[dict]
    tickets: list[dict]  # canonical references; see served_tickets()
    parts: dict[str, dict]
    planted: dict[str, list[str]] = field(default_factory=dict)
    # (ticket_no, field) pairs the ticketing system stores in lowercase: messy data the model
    # has to normalise before filtering or joining on it.
    lowercase_refs: list[tuple[str, str]] = field(default_factory=list)
    # The billing mock's seed: {"invoices": [...], "credit_notes": [...]}. Used only by OOD tasks.
    billing: dict = field(default_factory=dict)

    def served_tickets(self) -> list[dict]:
        """Ticket rows as the ticketing mock holds them, messy references included."""
        rows = [dict(t) for t in self.tickets]
        by_no = {row["ticket_no"]: row for row in rows}
        for ticket_no, name in self.lowercase_refs:
            by_no[ticket_no][name] = by_no[ticket_no][name].lower()
        return rows


def generate_world(seed: int, size: int = 32) -> World:
    """Build a world with `size` customers (at least 4). The same seed and size always give the
    same world. At the default size the customer list fits one observation, while an unfiltered
    ticket list does not, so the model has to filter. Planted cases, by key in `World.planted`:
    - `duplicate_name`: two customer ids sharing one name
    - `near_duplicate_name`: two customers whose names differ by one trailing letter
    - `out_of_stock_ticket`: an open ticket whose part has zero units everywhere
    - `stale_closed_ticket`: a closed ticket still listed in its customer's open_ticket_ids
    """
    if size < 4:
        raise ValueError(f"size must be at least 4 to fit the planted cases, got {size}")
    rng = random.Random(seed)

    def word(n: int) -> str:
        return "".join(rng.choice(SYLLABLES) for _ in range(n))

    def unique(make, taken: set) -> str:
        while (value := make()) in taken:
            pass
        taken.add(value)
        return value

    codes: set[str] = set()
    warehouses = sorted(unique(lambda: f"{word(1)[:3].upper():X<3}-{rng.randint(1, 9):02d}", codes) for _ in range(4))

    parts: dict[str, dict] = {}
    kinds: dict[str, str] = {}
    for _ in range(size // 2 + 3):
        label, kind = rng.choice(EQUIPMENT)
        number = unique(lambda: f"{word(1)[:2].upper():X<2}-{rng.randint(10, 999):03d}", set(parts))
        stocked = rng.sample(warehouses, rng.randint(1, len(warehouses)))
        parts[number] = {
            "description": f"{label}, model {word(2).upper()}",
            "unitPriceUsd": f"{rng.randint(1000, 150000) / 100:.2f}",
            "locations": [
                {"warehouseCode": code, "binLocation": f"{chr(65 + rng.randint(0, 7))}-{rng.randint(1, 12):02d}-{rng.randint(1, 4)}", "quantityOnHand": rng.randint(0, 40)}
                for code in sorted(stocked)
            ],
        }
        kinds[number] = kind

    customer_ids: set[str] = set()
    customers = []
    for _ in range(size):
        first, last, company = word(2).title(), word(2).title(), word(2)
        customers.append({
            "id": unique(lambda: f"C-{rng.randint(1000, 9999)}", customer_ids),
            "name": f"{first} {last}",
            "email": f"{first.lower()}@{company}.example",
            "phone": f"+1-555-{rng.randint(0, 9999):04d}",
            "open_ticket_ids": [],
        })
    # Planted: a second customer takes the first one's name (a different person, own contact info).
    customers[1]["name"] = customers[0]["name"]
    # Planted: a near-duplicate, so name lookups must match exactly.
    customers[3]["name"] = customers[2]["name"] + rng.choice("aeio")

    ticket_ids: set[str] = set()
    tickets = []

    def add_ticket(customer: dict, part: str | None, state: str) -> dict:
        ticket = {
            "ticket_no": unique(lambda: f"T-{rng.randint(1000, 9999)}", ticket_ids),
            "cust_ref": customer["id"],
            "summary": rng.choice(PROBLEMS).format(kinds[part] if part else "invoice copy").capitalize(),
            "part_ref": part,
            "state": state,
            "assigned_to": None if state == "open" and rng.random() < 0.5 else rng.choice(ENGINEERS),
            "opened_at": f"2026-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}",
        }
        tickets.append(ticket)
        if state != "closed":
            customer["open_ticket_ids"].append(ticket["ticket_no"])
        return ticket

    for customer in customers:
        for _ in range(rng.randint(0, 3)):
            add_ticket(customer, rng.choice([*parts, None]), rng.choice(STATES))

    # Planted: a part with no stock anywhere, on an open ticket.
    empty_part = rng.choice(list(parts))
    for location in parts[empty_part]["locations"]:
        location["quantityOnHand"] = 0
    out_of_stock = add_ticket(rng.choice(customers), empty_part, "open")

    # Planted: a closed ticket the CRM still lists as open (the systems disagree).
    stale_owner = rng.choice(customers)
    stale = add_ticket(stale_owner, rng.choice(list(parts)), "closed")
    stale_owner["open_ticket_ids"].append(stale["ticket_no"])

    # Messy data: some ticket rows reference customers and parts in lowercase.
    lowercase_refs = [(t["ticket_no"], "part_ref") for t in tickets if t["part_ref"] and rng.random() < 0.2]
    lowercase_refs += [(t["ticket_no"], "cust_ref") for t in tickets if rng.random() < 0.1]

    world = World(
        customers=customers,
        tickets=tickets,
        parts=parts,
        lowercase_refs=lowercase_refs,
        planted={
            "duplicate_name": [customers[0]["id"], customers[1]["id"]],
            "near_duplicate_name": [customers[2]["id"], customers[3]["id"]],
            "out_of_stock_ticket": [out_of_stock["ticket_no"]],
            "stale_closed_ticket": [stale["ticket_no"]],
        },
    )
    world.billing = generate_billing(world, seed)
    return world


def generate_billing(world: World, seed: int) -> dict:
    """Invoices for some of the world's customers, priced from its parts, with credit notes on
    some open ones. Its own RNG, so the rest of the world does not depend on it. Credit note ids
    count up from CN-3001, as the billing mock numbers new ones."""
    rng = random.Random(f"billing/{seed}")
    taken: set[str] = set()
    invoices, notes = [], []
    for customer in world.customers:
        for _ in range(rng.choice([0, 1, 1, 2])):
            while (invoice_id := f"INV-{rng.randint(1000, 9999)}") in taken:
                pass
            taken.add(invoice_id)
            lines = [
                {"sku": sku, "description": world.parts[sku]["description"], "quantity": rng.randint(1, 5), "unit_price_minor": round(float(world.parts[sku]["unitPriceUsd"]) * 100)}
                for sku in rng.sample(sorted(world.parts), rng.randint(1, 3))
            ]
            invoice = {"invoice_id": invoice_id, "account_id": customer["id"], "currency": "USD", "status": rng.choice(INVOICE_STATES), "lines": lines}
            invoices.append(invoice)
            if invoice["status"] == "open" and rng.random() < 0.3:
                total = sum(line["quantity"] * line["unit_price_minor"] for line in lines)
                notes.append({"credit_note_id": f"CN-{3001 + len(notes)}", "invoice_id": invoice_id, "amount_minor": rng.randint(total // 20, total // 4), "reason": rng.choice(CREDIT_REASONS)})
    return {"invoices": invoices, "credit_notes": notes}
