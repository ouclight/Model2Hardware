"""F08-C checks independent of generated artifacts and local source mirrors."""

import pytest

from model2hardware.mla_format import audit, read_parts, verify_credit
from model2hardware.resource_analysis import metric


@pytest.mark.parametrize(
    "history,pages,total",
    [(0, 1, 1160), (4096, 1, 4719752), (5759, 1, 6635528), (5760, 2, 6636684), (8192, 2, 9438348)],
)
def test_active_rows(history, pages, total):
    parts = read_parts(history)
    assert parts["tokens"] == history + 1
    assert parts["pages"] == pages
    assert parts["kv_bytes"] == (history + 1) * (512 + 64) * 2
    assert parts["page_id_bytes"] == pages * 4
    assert parts["length_bytes"] == 4
    assert parts["credited_read_bytes"] == total


@pytest.mark.parametrize("bad", [-1, 1.5, False])
def test_invalid_history(bad):
    with pytest.raises(ValueError, match="history"):
        read_parts(bad)


def test_format_credit():
    zero = metric(0, "B", "test", "format")
    verify_credit(zero, zero, 0, 0, partial=False)
    with pytest.raises(ValueError, match="credit"):
        verify_credit(zero, metric(1152, "B", "test", "duplicate"), 0, 0, partial=False)


@pytest.mark.parametrize("value", [1152, 1160, 1164, 6 * 1152 + 8])
def test_only_exact_incomplete_subtotal(value):
    zero = metric(0, "B", "test", "write")
    complete = metric(value, "B", "test", "read")
    partial = metric(None, "B", "test", "incomplete").model_copy(
        update={"status": "incomplete", "known_subtotal": value}
    )
    with pytest.raises(ValueError, match="credit"):
        verify_credit(complete, zero, 1160, 0, partial=True)
    if value == 1160:
        verify_credit(partial, zero, 1160, 0, partial=True)
    else:
        with pytest.raises(ValueError, match="credit"):
            verify_credit(partial, zero, 1160, 0, partial=True)


def test_reject_unpinned_input(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        audit(path, tmp_path)
