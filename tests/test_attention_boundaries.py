"""Guard against projection, wrapper copy and old-region double charges."""

import pytest

from model2hardware import attention_boundaries as att
from model2hardware.resource_analysis import metric


@pytest.mark.parametrize("fault", ["missing", "duplicate", "copy_size", "tmp", "merged", "sigmoid"])
def test_reject_wrong_plan(monkeypatch, fault):
    mla = fault in ("merged", "sigmoid")
    if mla:
        bad = att.plan(fault != "merged", fault == "sigmoid")
        monkeypatch.setattr(att, "plan", lambda *_: bad)
    else:
        rows = att.additions()
        if fault == "missing":
            rows.pop(5)
        elif fault == "duplicate":
            rows.append(rows[5])
        else:
            rows[5 if fault == "copy_size" else 4]["write_bytes"] = 0
        monkeypatch.setattr(att, "additions", lambda: rows)
    with pytest.raises(ValueError):
        att.layer_events(mla, "fused")


@pytest.mark.parametrize("owner", ["output_sigmoid", "cache_read", "pv", "v_expand", "kv_a_proj"])
def test_retained_access(owner):
    key = "model.layer.003.attention." + owner
    pair = att.retained_credits(("model.layer.003.attention",), 5759, "fused")[key]
    values = {}
    for field, amount in zip(("logical_read", "logical_write"), pair, strict=True):
        m = metric(amount, "B", "fixture", "old")
        if field == "logical_read" and owner in ("cache_read", "kv_a_proj"):
            m = metric(None, "B", "fixture", "old")
            m.status = "incomplete"
            m.known_subtotal = amount
        values[field] = m
    att.check_retained(key, values, pair)
    values["logical_read"].value = 24576
    with pytest.raises(ValueError):
        att.check_retained(key, values, pair)
