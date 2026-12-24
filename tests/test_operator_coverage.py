"""F08-A ledger checks that do not rely on local generated outputs."""

import ast
import csv
import io
import json
from pathlib import Path

import pytest

from model2hardware import operator_coverage as oc
from model2hardware.resource_analysis import metric
from scripts.audit_kimi3_f08 import csv_text, flatten


@pytest.mark.parametrize("payload", [b"", b"{}", b'{"semantic_coverage":"not_verified"}'])
def test_only_pinned_input(tmp_path, payload):
    p = tmp_path / "data.json"
    p.write_bytes(payload)
    with pytest.raises(ValueError, match="pinned"):
        oc.audit(p)


def test_scenarios_are_distinct():
    assert len(oc.REFERENCES) == 8
    assert set(oc.REFERENCES.values()) == {
        (m, h, r)
        for m in ("fused", "materialized")
        for h, r in [(0, 20), (4096, 20), (4096, 40), (8192, 20)]
    }


@pytest.mark.parametrize("flops", [0, 6, 10, None])
def test_two_flops_per_fma(flops):
    ms = {
        "macs": metric(3, "MAC", "F-C-CONTRACT-1", "fixture"),
        "flops": metric(flops, "FLOPs", "F-C-CONTRACT-1", "fixture"),
    }
    if flops == 6:
        assert oc.arithmetic(ms) == "F-C-CONTRACT-1"
    else:
        with pytest.raises(ValueError, match="contraction"):
            oc.arithmetic(ms)


@pytest.mark.parametrize("rule", ["F-C-UNKNOWN", "new-rule"])
def test_mismatched_rules(rule):
    ms = {
        "macs": metric(None, "MAC", rule, "fixture"),
        "flops": metric(None, "FLOPs", "new-rule", "fixture"),
    }
    with pytest.raises(ValueError):
        oc.arithmetic(ms)


def test_missing_special_is_not_an_unknown_or_known_zero():
    assert oc.status({}, "special_operations") == "not_emitted"
    for count, status in ((0, "known"), (None, "unknown")):
        m = metric(count, "count", "F-C-SPECIAL-1", "fixture")
        assert oc.status({"special_operations": m}, "special_operations") == status
    with pytest.raises(KeyError):
        oc.status({}, "logical_read")


def test_split_integer_and_fp_add_scalar():
    def row(rule):
        return dict(
            node_id="x",
            operator="add_scalar",
            support="represented",
            rule=rule,
            status=dict.fromkeys((*oc.FIELDS, *oc.DTYPES, "test_scope"), "known"),
            unsupported_reason=None,
            test="",
            formula="example",
        )

    groups = oc.group_counts([row("integer"), row("float"), row("float")])
    assert [(r["rule"], r["occurrences"]) for r in groups] == [("float", 2), ("integer", 1)]


def test_count_examples_exist_and_are_scoped():
    source = Path("tests/test_resource_analysis.py")
    names = {n.name for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)}
    assert {"test_" + name for name in (*oc.COUNT_TESTS.values(), oc.GENERATED)} <= names
    assert oc.evidence("x.router.topk", "F-C-COMPARE-1")[0] == "unknown_guard"
    assert oc.evidence("x.layer.003.attention.pv", "F-C-CONTRACT-1")[0] == "fixture_assertion"
    assert oc.evidence("x.layer.007.attention.pv", "F-C-CONTRACT-1")[0] == "rule_example"
    assert oc.evidence("x.gate_format", "F-C-UNKNOWN") == ("unmapped", "")


def test_csv_keeps_input_order_nulls_and_partial_zero():
    t = {
        k: {
            "storage_id": "shared",
            **{name: {"value": value} for name in ("shape", "stored_shape", *oc.DTYPES)},
        }
        for k, value in [("i", None), ("j", "BF16")]
    }
    row = dict(
        inputs=["j", "i"],
        output="j",
        status=dict.fromkeys((*oc.FIELDS, "test_scope"), "unknown"),
        metrics={"logical_read": {"known_subtotal": 0, "value": None}},
    )
    row["status"]["logical_read"] = "incomplete"
    out = next(csv.DictReader(io.StringIO(csv_text([flatten(row, t)]))))
    assert json.loads(out["input_compute_dtype"]) == ["BF16", None]
    assert json.loads(out["input_storage_id"]) == ["shared", "shared"]
    assert out["logical_read_value"] == "" and out["logical_read_known_subtotal"] == "0"
    assert out["logical_read_status"] == "incomplete"
