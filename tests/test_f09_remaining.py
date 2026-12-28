"""F09-F: storage eligibility, physical row partitions and access ownership."""

from collections import defaultdict

import pytest

from evals.m2.audit_f09_remaining import (
    EXPECTED,
    PACKED,
    check_experts,
    check_kda,
    classify,
    layout,
    partition,
)

GATE = "selected_experts.gate_proj"
UP = "selected_experts.up_proj"


@pytest.mark.parametrize(
    ("family", "op", "group"),
    [
        ("KDA.f_a_proj", "matmul", "kda_packed"),
        ("KDA.o_proj", "matmul", "kda_linear"),
        ("KDA.recurrence.prediction", "state_matvec", "kda_internal"),
        ("MoE." + GATE, "expert_batched_matmul", "expert_strided"),
        ("MoE.selected_experts.down_proj", "expert_batched_matmul", "expert_fused_down"),
        ("MLA.g_proj", "matmul", "mla_linear"),
        ("MLA.q_absorb", "batched_matmul", "mla_bmm"),
        ("MLA.qk", "batched_matmul", "mla_attention"),
    ],
)
def test_gap(family, op, group):
    assert classify(family, op) == group
    assert sum(EXPECTED.values()) == 906
    with pytest.raises(ValueError):
        classify(family, "unrecognized")


def test_kda_six_segments():
    assert partition(PACKED, 1, 98752) == 98752
    for key, start, size in zip(
        PACKED, [0, 24576, 49152, 73728, 98304, 98560], [24576] * 4 + [256, 192], strict=True
    ):
        assert layout(key) == ("in_proj_qkvgfab", 1, start, size, 98752)
    assert layout("f_b_proj") == ("f_b_proj", 1, 0, 24576, 24576)
    assert layout("o_proj") == ("o_proj", 1, 0, 14336, 14336)


def test_expert_strides():
    assert partition([GATE, UP], 16, 12288) == 196608
    for key, start in [(GATE, 0), (UP, 6144)]:
        assert layout(key) == ("workspace2.gemm1", 16, start, 6144, 12288)
    with pytest.raises(ValueError):
        layout("selected_experts.down_proj")


@pytest.mark.parametrize(
    ("roles", "rows", "stride"),
    [
        ([GATE, UP], 1, 196608),
        ([GATE, GATE], 16, 12288),
        ([UP], 16, 12288),
        (list(PACKED)[:-1], 1, 98752),
        (list(PACKED), 1, 98754),
    ],
)
def test_invalid_storage(roles, rows, stride):
    with pytest.raises(ValueError):
        partition(roles, rows, stride)


def metric(value, mac=False):
    return dict(
        unit="MAC" if mac else "B",
        status="known" if mac else "unknown" if value is None else "incomplete",
        value=value if mac else None,
        known_subtotal=None if mac else value,
    )


@pytest.mark.parametrize(
    "fault", ["up_write", "weighted_write", "swap", "down_shape", "route", "accumulator"]
)
def test_fused_expert(fault):
    tensors, inputs, metrics = {}, {}, {}
    for role, src, dest, width in [
        ("gate", "dispatch", "situ.gate_float", 3072),
        ("up", "dispatch", "situ.up_float", 3072),
        ("down", "situ.cast_back", "weighted", 3584),
    ]:
        key = role + "_proj"
        inputs[key] = {src + ".out", role + "_format.out"}
        tensors[key + ".out"] = dict(
            consumers=[dest],
            shape=dict(value=[1, 1, 16, width]),
            storage_dtype=dict(value=None),
            compute_dtype=dict(value="BF16"),
            accumulation_dtype=dict(value="FP32"),
        )
        metrics[key, "macs"] = metric(176160768, True)
    inputs["weighted"] = {"down_proj.out", "weight_view.out"}
    tensors["weighted.out"] = dict(consumers=["combine"])
    for name, r, w in [
        ("gate_proj", 7168, 196608),
        ("up_proj", None, None),
        ("situ.cast_back", 196608, 98304),
        ("down_proj", 98304, 114688),
        ("weighted", None, None),
        ("combine", 114688, 7168),
    ]:
        metrics[name, "logical_read"] = metric(r)
        metrics[name, "logical_write"] = metric(w)
    check_experts("", tensors, inputs, metrics)
    if fault == "swap":
        tensors["up_proj.out"]["consumers"] = ["situ.gate_float"]
    elif fault == "down_shape":
        tensors["down_proj.out"]["shape"]["value"][-1] = 3072
    elif fault == "route":
        inputs["weighted"].remove("weight_view.out")
    elif fault == "accumulator":
        tensors["up_proj.out"]["accumulation_dtype"]["value"] = "BF16"
    else:
        metrics["weighted" if fault == "weighted_write" else "up_proj", "logical_write"] = metric(
            114688
        )
    with pytest.raises(ValueError):
        check_experts("", tensors, inputs, metrics)


@pytest.mark.parametrize("fault", ["alias", "read", "write", "weight", "consumer"])
def test_kda_binding(fault):
    base = "l.attention."
    ts, inputs, aliases, m = {}, {}, defaultdict(set), {}
    for role, k, n, source in [
        *((r, 7168, n, "l.pre_attention.cast_back") for r, n in PACKED.items()),
        ("f_b_proj", 128, 12288, base + "f_a_proj"),
        ("o_proj", 12288, 7168, base + "flatten"),
    ]:
        key = base + role
        x = source + ".out"
        ts.setdefault(x, dict(shape=dict(value=[1, 1, k])))
        inputs[key] = {x, key + ".weight"}
        ts[key + ".weight"] = dict(
            id=key + ".weight",
            shape=dict(value=[k, n]),
            stored_shape=dict(value=[n, k]),
            role="weight",
            storage_dtype=dict(value="BF16"),
        )
        ts[key + ".out"] = dict(
            id=key + ".out",
            shape=dict(value=[1, 1, n]),
            storage_id=key,
            storage_dtype=dict(value="BF16" if role in list(PACKED)[:4] else None),
            stored_shape=dict(value=None),
        )
        aliases[key].add(key + ".out")
        m[key, "macs"] = metric(k * n, True)
        m[key, "logical_read"] = metric(2 * k * n + (0 if role in list(PACKED)[1:] else 2 * k))
        m[key, "logical_write"] = metric(
            {"q_proj": 98752, "f_b_proj": 24576, "o_proj": 14336}.get(role)
        )
    aliases[base + "g_proj"].add(base + "output_gate_heads.out")
    aliases[base + "f_b_proj"].add(base + "gate_heads.out")
    for r, c in [
        ("f_a_proj", "f_b_proj"),
        ("b_proj", "recurrence.beta_sigmoid"),
        ("f_b_proj", "gate_heads"),
    ]:
        ts[base + r + ".out"]["consumers"] = [base + c]
    check_kda("l", ts, inputs, aliases, m)
    if fault == "alias":
        aliases[base + "f_b_proj"].pop()
    elif fault == "read":
        m[base + "f_a_proj", "logical_read"]["known_subtotal"] += 14336
    elif fault == "write":
        m[base + "b_proj", "logical_write"] = metric(192)
    elif fault == "weight":
        ts[base + "o_proj.weight"]["storage_dtype"]["value"] = "FP16"
    else:
        ts[base + "b_proj.out"]["consumers"] = []
    with pytest.raises(ValueError):
        check_kda("l", ts, inputs, aliases, m)
