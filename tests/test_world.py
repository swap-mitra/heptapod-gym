import pytest

from heptapod_gym.world import generate_world


def test_same_seed_same_world_and_different_seed_different_world():
    assert generate_world(7) == generate_world(7)
    assert generate_world(7) != generate_world(8)


@pytest.mark.parametrize("seed", range(200))
def test_world_is_consistent_across_systems(seed):
    world = generate_world(seed)
    customers = {c["id"]: c for c in world.customers}
    tickets = {t["ticket_no"]: t for t in world.tickets}
    assert len(customers) == len(world.customers) and len(tickets) == len(world.tickets)
    stale = world.planted["stale_closed_ticket"][0]
    for ticket in world.tickets:
        assert ticket["cust_ref"] in customers
        assert ticket["part_ref"] is None or ticket["part_ref"] in world.parts
        assert ticket["state"] in ("open", "in_progress", "closed")
        listed = ticket["ticket_no"] in customers[ticket["cust_ref"]]["open_ticket_ids"]
        assert listed == (ticket["state"] != "closed" or ticket["ticket_no"] == stale)
    for customer in world.customers:
        assert all(t in tickets and tickets[t]["cust_ref"] == customer["id"] for t in customer["open_ticket_ids"])


@pytest.mark.parametrize("seed", range(50))
def test_planted_cases_are_present(seed):
    world = generate_world(seed)
    tickets = {t["ticket_no"]: t for t in world.tickets}
    names = {c["id"]: c["name"] for c in world.customers}

    first, second = world.planted["duplicate_name"]
    assert first != second and names[first] == names[second]
    assert sum(name == names[first] for name in names.values()) >= 2

    empty = tickets[world.planted["out_of_stock_ticket"][0]]
    assert empty["state"] == "open"
    assert all(loc["quantityOnHand"] == 0 for loc in world.parts[empty["part_ref"]]["locations"])

    assert tickets[world.planted["stale_closed_ticket"][0]]["state"] == "closed"

    near, other = (names[i] for i in world.planted["near_duplicate_name"])
    assert other != near and other.startswith(near) and len(other) == len(near) + 1

    # Messy refs are lowercase only in what the mock serves; the canonical rows stay clean.
    served = {t["ticket_no"]: t for t in world.served_tickets()}
    for ticket_no, field in world.lowercase_refs:
        assert served[ticket_no][field] == tickets[ticket_no][field].lower() != tickets[ticket_no][field]


def test_size_below_planted_minimum_is_rejected():
    with pytest.raises(ValueError):
        generate_world(0, size=3)
