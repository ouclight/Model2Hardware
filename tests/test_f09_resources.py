"""F09-P: independent examples for historical deltas and incomplete accounting."""

import pytest

from evals.m2.audit_f09_resources import (
    PHASE,
    SPECIAL,
    UNITS,
    check_weight,
    crosscheck,
    expected,
    group,
    rollup,
    value,
)


def leaf(role):
    row = dict(node_id=PHASE + ".layer.003.attention." + role, operator=role)
    for field in UNITS:
        row[field + "_status"] = "known"
        row[field] = "0"
        row[field + "_subtotal"] = ""
    return row


def test_history_zero():
    assert SPECIAL not in expected(leaf("softmax.max"), 0, "fused")[1]
    assert expected(leaf("softmax.exp"), 0, "fused")[1][SPECIAL] == ("known", 96)
    assert expected(leaf("softmax.sum"), 0, "fused")[1]["flops"] == ("known", 0)
    assert expected(leaf("qk"), 0, "fused")[1]["macs"] == ("known", 55296)
    assert expected(leaf("pv"), 0, "fused")[1]["macs"] == ("known", 49152)


def test_page_increment():
    r = leaf("cache_read")
    a, b = [expected(r, s, "fused")[1] for s in (5759, 5760)]
    assert b["logical_read"][1] - a["logical_read"][1] == 1156
    assert b[SPECIAL][1] - a[SPECIAL][1] == 6
    r["node_id"] = PHASE + ".metadata.addressing"
    a, b = [expected(r, s, "fused")[1] for s in (5759, 5760)]
    assert a[SPECIAL] == b[SPECIAL] == ("known", 16)
    assert b["logical_read"] == ("incomplete", 104)
    assert b["logical_write"] == ("incomplete", 64)


def test_sigmoid_is_exclusive():
    r = leaf("output_sigmoid")
    r.update(logical_read_status="unknown", logical_read="")
    assert expected(r, 4096, "fused")[1]["logical_read"] == ("unknown", None)
    assert expected(r, 4096, "materialized")[1]["logical_read"] == ("incomplete", 24576)


@pytest.mark.parametrize("i,kind", [(0, "KDA"), (3, "MLA"), (91, "MLA"), (92, "MLA")])
def test_layer_groups(i, kind):
    prefix = f"{PHASE}.layer.{i:03d}."
    assert group(prefix + "attention.o_proj") == kind
    assert group(prefix + "ffn.merge") == ("MoE" if i else "dense")
    assert group(prefix + "attention_prefix.reset") == "AttnRes_and_residual"


def test_rollup():
    assert rollup([("unknown", None)]) == ("incomplete", 0)
    assert rollup([("incomplete", 10), ("known", 5)]) == ("incomplete", 15)
    assert rollup([("known", 0)]) == ("known", 0)
    assert check_weight(12, 15, "weight") == 3


@pytest.mark.parametrize(
    "status,v,sub",
    [
        ("unknown", 0, None),
        ("known", 1, 1),
        ("incomplete", None, None),
        ("known", None, None),
        ("incomplete", 0, 1),
        ("known", -1, None),
    ],
)
def test_reject_false_totals(status, v, sub):
    with pytest.raises(ValueError):
        value(dict(status=status, value=v, known_subtotal=sub))


@pytest.mark.parametrize("read", [None, 11])
def test_missing_weight(read):
    with pytest.raises(ValueError):
        check_weight(12, read, "weight")


def example():
    row = dict(
        mode="fused",
        scene="baseline",
        history=4096,
        sha256="abc",
        macs=114661310464,
        flops=278447371371,
        logical_read=137650994132,
        logical_write=532963332,
        weight_read=136990262400,
        weight_resident=1559965580416,
        active_state=562646016,
        request_blocks=637009920,
        page_overhead=74363904,
        resident_subtotal=1560602590336,
    )
    life = dict(
        inputs=[dict(mode="fused", scene="baseline", history=4096, sha256="abc", splits=8)],
        conditional_peaks={f"fused-k8-{i}": {"all": {"bytes": 100 + i}} for i in range(20)},
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    precision = dict(
        scenarios={
            "fused-baseline": dict(
                sha256="abc",
                history=4096,
                macs=row["macs"],
                compute_dtype={"unknown_macs": 65823883264},
                accumulation_dtype={"unknown_macs": 66040938496},
            )
        }
    )
    return row, life, precision


@pytest.mark.parametrize(
    "key",
    [
        "macs",
        "flops",
        "logical_read",
        "logical_write",
        "weight_read",
        "weight_resident",
        "request_blocks",
        "active_state",
        "page_overhead",
        "resident_subtotal",
        "sha256",
    ],
)
def test_crosscheck_rejects_drift(key):
    row, life, precision = example()
    result = crosscheck(row, life, precision)
    assert result["other_read_subtotal"] == 660731732
    assert result["conditional_max_peak"] == 119
    row[key] = "changed" if key == "sha256" else row[key] + 1
    with pytest.raises(ValueError):
        crosscheck(row, life, precision)


def test_global_peak_stays_unknown():
    row, life, precision = example()
    life["temporary_peak_bytes"] = 119
    with pytest.raises(ValueError):
        crosscheck(row, life, precision)
