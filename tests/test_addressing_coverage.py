"""F08-D unique active metadata and conditional exclusions."""

from collections import Counter

import pytest

from model2hardware.addressing_coverage import audit, excluded, field_rows
from model2hardware.hybrid_layout import plan


def geometry(history):
    mla = [*range(3, 92, 4), 92]
    return plan(history + 1, [i for i in range(93) if i not in mla], mla)


@pytest.mark.parametrize(
    "s,read,write,consumer",
    [
        (0, 100, 60, 936),
        (4096, 100, 60, 936),
        (5759, 100, 60, 936),
        (5760, 104, 64, 1032),
        (8192, 104, 64, 1032),
        (11520, 108, 68, 1128),
    ],
)
def test_active_bytes(s, read, write, consumer):
    rows = field_rows("p", s, geometry(s))
    totals = Counter()
    for r in rows:
        totals[r["side"], r["direction"]] += r["credited_bytes"]
    assert totals == {
        ("producer", "read"): read,
        ("producer", "write"): write,
        ("consumer", "read"): consumer,
    }
    assert Counter(r["side"] for r in rows) == {"producer": 14, "consumer": 210}
    assert {r["credited_bytes"] for r in rows if r["field"] == "state_indices"} == {4}
    slots = [r for r in rows if r["field"] == "slot_mappings"]
    assert Counter(r["credited_bytes"] for r in slots) == {8: 24, 32: 1}


@pytest.mark.parametrize("history", [-1, False, 1.5])
def test_invalid_history(history):
    with pytest.raises(ValueError, match="geometry"):
        field_rows("p", history, geometry(0))


@pytest.mark.parametrize("fault", ["page", "blocks", "duplicate", "kind", "group"])
def test_inconsistent_case(fault):
    case = geometry(4096)
    if fault == "page":
        case["manager_block_tokens"] = 128
    elif fault == "blocks":
        case["request_blocks"] += 1
    elif fault == "duplicate":
        case["groups"][1]["layers"][0] = case["groups"][0]["layers"][0]
    elif fault == "kind":
        case["groups"][0]["kind"] = "MLA"
    else:
        case["groups"][-1]["request_blocks"] += 1
    with pytest.raises(ValueError):
        field_rows("p", 4096, case)


def test_excluded_extents_are_not_transfers():
    entries = excluded()
    assert len({r["item"] for r in entries}) == 10
    assert all(not r["credited"] and r["actual_transfer_bytes"] is None for r in entries)


def test_non_reference_fails_before_reading_sources(tmp_path):
    p = tmp_path / "other.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        audit(p, tmp_path)
