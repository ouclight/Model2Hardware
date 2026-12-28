"""F09-O: verify workload and prevent storage or API hints leaking into arithmetic."""

from collections import Counter

import pytest

from evals.m2.audit_f09_precision import (
    FIELDS,
    check,
    precision,
    schedule,
    summarize,
)


@pytest.mark.parametrize("history", [0, 4096, 5758, 5759, 5760, 5761, 8192])
def test_matrix(history):
    plan = schedule(history)
    assert len(plan) == 1738
    rows = [
        dict(family=f, macs=n, path=p, **dict(zip(FIELDS, precision(f, p), strict=True)))
        for f, n, p in plan.values()
    ]
    result = summarize(rows)
    variable = 24 * 96 * (history + 1) * (576 + 512)
    total = 104391147520 + variable
    assert result["macs"] == total
    expert = 92 * 16 * 3 * 3072 * 3584
    state = 69 * 2 * 96 * 128 * 128
    assert result["accumulation_dtype"] == dict(unknown=1462, unknown_macs=total - expert)
    assert result["compute_dtype"] == dict(unknown=1324, unknown_macs=total - expert - state)
    assert result["storage_dtype"] == dict(
        unknown=254, unknown_macs=expert // 3 + state + 24 * 96 * 576 * (history + 1)
    )
    assert result["by_path"]["linear"]["macs"] == 54297526272
    assert sum(v["nodes"] for v in result["by_path"].values()) == 1738
    assert Counter(r["path"] for r in rows if r["storage_dtype"] is None) == {
        "marlin": 92,
        "qk": 24,
        "state": 138,
    }


@pytest.mark.parametrize(
    "family,path,expected",
    [
        ("MoE.router.projection", "router", ("FP32", None, None)),
        ("MLA.q_a_proj", "mla_split", ("BF16", None, None)),
        ("MLA.q_absorb", "bmm", ("BF16", None, None)),
        ("KDA.q_proj", "linear", ("BF16", None, None)),
        ("KDA.recurrence.readout", "state", (None, "FP32", None)),
        ("MLA.qk", "qk", (None, None, None)),
        ("MLA.pv", "pv", ("BF16", None, None)),
        ("MoE.selected_experts.down_proj", "marlin", (None, "BF16", "FP32")),
        ("MoE.selected_experts.gate_proj", "marlin", ("BF16", "BF16", "FP32")),
    ],
)
def test_product_precision(family, path, expected):
    assert precision(family, path) == expected


@pytest.mark.parametrize(
    "change", ["producer", "operator", "support", "mac", "flop", "formula", *FIELDS]
)
def test_reject_inference_and_count_drift(change):
    key = "projection"
    spec = ("MoE.router.projection", 6, "router")
    node = dict(operator="matmul", support="represented")
    t = dict(
        producer=key,
        storage_dtype={"value": "FP32"},
        compute_dtype={"value": None},
        accumulation_dtype={"value": None},
    )
    mac = dict(status="known", formula_ref="spec/F-C-CONTRACT-1", value=6)
    flop = mac | {"value": 12}
    assert check(key, spec, node, t, mac, flop)["conditional_operand"] == "BF16"
    if change in FIELDS:
        t[change]["value"] = "BF16" if change == "storage_dtype" else "FP32"
    elif change == "producer":
        t["producer"] = "other"
    elif change in node:
        node[change] = "bad"
    elif change == "formula":
        mac["formula_ref"] = "other"
    elif change == "mac":
        mac["status"] = "incomplete"
    else:
        flop["value"] = 6
    with pytest.raises(ValueError, match="F09-O"):
        check(key, spec, node, t, mac, flop)


def test_families_are_not_interchangeable():
    plan = schedule(4096)
    rows = [
        dict(family=f, macs=n, path=p, **dict(zip(FIELDS, precision(f, p), strict=True)))
        for f, n, p in plan.values()
    ]
    rows[0]["path"] = "router"
    with pytest.raises(ValueError, match="path totals"):
        summarize(rows)
