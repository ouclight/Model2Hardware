"""Independent small checks for F09-B. IDs are synthetic, not runtime observations."""

import pytest

from evals.m2.audit_f09_addressing import (
    audit,
    candidates,
    example,
    insert_location,
    read_trace,
    slot,
)


@pytest.mark.parametrize(
    ("history", "pages", "last", "current", "masked"),
    [
        (0, [7], (0, 7, 0), 40320, 31),
        (5758, [7], (0, 7, 5758), 46078, 1),
        (5759, [7], (0, 7, 5759), 46079, 0),
        (5760, [7, 2], (1, 2, 0), 11520, 31),
        (5761, [7, 2], (1, 2, 1), 11521, 30),
        (8192, [7, 2], (1, 2, 2432), 13952, 31),
    ],
)
def test_non_contiguous_pages(history, pages, last, current, masked):
    row = example(history, [[8], [6], [1], pages], 10000, 1)
    assert row["last"] == last
    assert row["mla_slot"] == current
    assert row["kda_indices"] == [8, 6, 1]
    assert row["kda_unused_slots"] == [80000 + history, 60000 + history, 10000 + history]
    assert row["masked_lanes_per_head_group"] == masked
    assert row["distinct_columns"] == len(pages)


def test_split_masks_are_not_active_positions():
    # Ends at 17 and 33. An unmasked first tile would revisit 17..31.
    one, tail = read_trace([3], 33, 1)
    two, extra = read_trace([3], 33, 2)
    four, padding = read_trace([3], 33, 4)
    assert one == two == four == [(0, 3, i) for i in range(33)]
    assert (tail, extra, padding) == (31, 31, 95)
    assert read_trace([3], 1, 4) == ([(0, 3, 0)], 31)


def test_dummy_and_disabled_mapping_are_different():
    assert slot([], 5760, 5760, real=False) == -1
    assert slot([7], 5760, 5760, enabled=False) == -1
    with pytest.raises(ValueError, match="missing page"):
        slot([], 5760, 5760, enabled=False)
    with pytest.raises(ValueError, match="missing page"):
        slot([7], 5760, 5760)


def test_stale_tail_never_read_and_large_page_has_wide_offset():
    trace, _ = read_trace([400000, -1], 5760, 1)
    assert trace[-1] == (0, 400000, 5759)
    # Page ID fits int32. CUDA MLA explicitly widens before stride multiplication.
    assert trace[-1][1] * 5760 * 576 > 2**31
    assert slot([5, -1], 5759, 5760) == 34559


def test_repeated_page_is_two_logical_positions_but_not_an_admissible_case():
    trace, _ = read_trace([8, 8], 5761, 1)
    assert trace[0] == (0, 8, 0) and trace[-1] == (1, 8, 0)
    assert len(trace) == 5761
    with pytest.raises(ValueError, match="repeated"):
        example(5760, [[1], [2], [3], [8, 8]], 10000, 1)


@pytest.mark.parametrize("bad", [-1, 0, True, 2**31, 1.5])
def test_invalid_active_page(bad):
    with pytest.raises(ValueError, match="INT32"):
        read_trace([bad], 1, 1)
    with pytest.raises(ValueError, match="INT32"):
        slot([bad], 0, 5760)


def test_no_extra_state_column():
    with pytest.raises(ValueError, match="state width"):
        example(5760, [[1], [2], [3], [4, 5]], 5760, 1)
    with pytest.raises(ValueError, match="active columns"):
        example(1, [[1, 8], [2], [3], [4]], 10000, 1)


def test_event_counts_have_no_duplicate_length_or_v_read():
    prod, read = candidates(4096)
    assert prod == {"quotient": 4, "remainder": 4, "slot_multiply": 4, "slot_add": 4}
    assert len(read) == 6 and set(read.values()) == {4097}
    assert sum(read.values()) * 24 == 589968
    assert candidates(5760)[1]["page_i32_to_i64"] == 5761


def test_unregistered_artifact_fails_before_interpretation(tmp_path):
    path = tmp_path / "unregistered.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="unregistered"):
        audit(path, [])


def test_unused_row_never_reads_stale_table_or_inserts_pad():
    assert read_trace([], 0, 4) == ([], 0)
    assert read_trace([-1], 0, 1) == ([], 0)
    assert insert_location(slot([], 0, 5760, real=False)) is None
    assert insert_location(0) == (0, 0)
    assert insert_location(11520) == (2, 0)
    with pytest.raises(ValueError, match="INT64"):
        insert_location(2**63)


@pytest.mark.parametrize(("length", "splits"), [(-1, 1), (0, 0), (1, False), (1.0, 2)])
def test_invalid_lengths_and_splits(length, splits):
    with pytest.raises(ValueError, match="length/splits"):
        read_trace([], length, splits)


def test_producer_credits_cannot_move_between_fields():
    from evals.m2.audit_f09_addressing_matrix import check_producers
    from model2hardware.addressing_producer import producer_rows

    fields = [
        dict(
            owner="a",
            boundary=r["boundary"],
            field=r["field"],
            direction=r["direction"],
            credited_bytes=r["size_bytes"],
        )
        for r in producer_rows("a", 5, 4)
    ]
    check_producers(fields, "a", 2)
    with pytest.raises(ValueError):
        check_producers(fields, "a", 1)
    with pytest.raises(ValueError):
        check_producers(fields[:-1], "a", 2)
    fields[0]["credited_bytes"] += 4
    fields[1]["credited_bytes"] -= 4
    with pytest.raises(ValueError):
        check_producers(fields, "a", 2)
