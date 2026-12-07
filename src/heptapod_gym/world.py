"""World generator: one RNG seed gives consistent seed data for all three Heptapod mocks.

The result plugs straight into each mock's `create_app(seed=...)`: CRM customers, ticketing rows
and inventory parts, in the shapes those modules' `SEED` constants use. Every world also carries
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


@dataclass
class World:
    """Seed data for the three mocks plus pointers to the planted hard cases."""

    customers: list[dict]
    tickets: list[dict]
    parts: dict[str, dict]
    planted: dict[str, list[str]] = field(default_factory=dict)


def generate_world(seed: int, size: int = 8) -> World:
    """Build a world with `size` customers (at least 4). The same seed and size always give the
    same world. Planted cases, by key in `World.planted`:
    - `duplicate_name`: two customer ids sharing one name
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
    warehouses = sorted(unique(lambda: f"{word(1)[:3].upper():X<3}-{rng.randint(1, 9):02d}", codes) for _ in range(3))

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
        for _ in range(rng.randint(0, 2)):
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

    return World(
        customers=customers,
        tickets=tickets,
        parts=parts,
        planted={
            "duplicate_name": [customers[0]["id"], customers[1]["id"]],
            "out_of_stock_ticket": [out_of_stock["ticket_no"]],
            "stale_closed_ticket": [stale["ticket_no"]],
        },
    )
