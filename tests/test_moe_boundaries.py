"""I03 must reject extra transfers even on leaves with no new activation charge."""

import pytest

from model2hardware import moe_boundaries as moe
from model2hardware.resource_analysis import metric


@pytest.mark.parametrize("fault", ["missing", "extra", "fallback", "wrong_operation"])
def test_direct_only(monkeypatch, fault):
    ops = moe.access_plan(fault != "fallback")
    if fault == "missing":
        ops.pop()
    if fault == "extra":
        ops.append(ops[5])
    if fault == "wrong_operation":
        ops[5]["operation"] = "finalize_copy"
    monkeypatch.setattr(moe, "access_plan", lambda alias: ops)
    with pytest.raises(ValueError):
        moe.direct_events()


@pytest.mark.parametrize(
    "name",
    [
        "router.sigmoid",
        "router.topk",
        "router.runtime_routing",
        "selected_experts.combine",
        "selected_experts.weighted",
        "shared.up_proj",
        "selected_experts.up_gather",
    ],
)
def test_conflicting_read(name):
    values = {}
    for i, key in enumerate(("logical_read", "logical_write")):
        m = metric(None, "B", "F-C-TRAFFIC-1", "unresolved")
        if name in moe.ROUTING:
            m = metric(moe.ROUTING[name][i], "B", "fixture", "route")
            m.formula_ref = moe.ROUTING_RULE
        elif i == 0 and name in moe.WEIGHTS:
            m.status = "incomplete"
            m.known_subtotal = moe.WEIGHTS[name]
            m.formula_ref = moe.WEIGHT_RULE
        values[key] = m
    moe.verify_prior(name, values)
    read = values["logical_read"]
    if read.status == "known":
        read.value += 4
    else:
        read.status = "incomplete"
        read.known_subtotal = (read.known_subtotal or 0) + 7168
    with pytest.raises(ValueError):
        moe.verify_prior(name, values)
