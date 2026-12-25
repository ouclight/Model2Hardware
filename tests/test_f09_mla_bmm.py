"""Check MLA BMM head layouts, logical credits, and the preallocated V target."""

from collections import defaultdict

import pytest

from evals.m2.audit_f09_mla_bmm import CACHE, PHASE, PROJECTION, check_layer, layouts, operand
from tests.test_f09_remaining import metric

P = PHASE + ".layer.092.attention."


def test_transposed_blas_operands():
    q, v = layouts()
    assert [q[k] for k in ("transa", "transb", "m", "n", "k", "lda", "ldb", "ldc")] == [
        "N",
        "N",
        512,
        1,
        128,
        512,
        18432,
        512,
    ]
    assert [v[k] for k in ("transa", "transb", "m", "n", "k", "lda", "ldb", "ldc")] == [
        "T",
        "N",
        128,
        1,
        512,
        512,
        49152,
        12288,
    ]
    assert q["output_target"] == "new" and v["output_target"] == "attn_out"
    assert q["stride_b"] == 192 and v["stride_b"] == 512
    assert [r["stride_c"] for r in (q, v)] == [512, 128]
    assert all(r["batches"] == 96 and not r["aten_prepare_clone"] for r in (q, v))
    # Last head ends exactly at the end of the single cold parameter bank.
    assert v["weight_offset_elements"] + 95 * v["stride_a"] + 128 * 512 == 24576 * 512


@pytest.mark.parametrize(
    "stride", [(192, 127, 1), (512, 1, 127), (192, 192, 2), (0, 192, 1), (192, 0, 1)]
)
def test_no_unsupported_prepare(stride):
    with pytest.raises(ValueError):
        operand(stride, 128, 128)


def fixture():
    ts, stores, aliases, inputs, metrics, nodes = {}, {}, defaultdict(set), {}, {}, {}

    def tensor(name, dims, consumers, *, storage=None, stored=None):
        key = P + name
        tid = key + ".out" if name != "kv_b_weight" else key
        sid = P + storage + ".storage" if storage else tid + ".storage"
        aliases[sid].add(tid)
        ts[tid] = dict(
            storage_id=sid,
            producer=key,
            consumers=[P + c for c in consumers],
            shape=dict(value=dims),
            stored_shape=dict(value=stored),
            storage_dtype=dict(value="BF16" if stored else None),
            compute_dtype=dict(value=None),
            accumulation_dtype=dict(value=None),
        )
        for c in consumers:
            inputs.setdefault(P + c, set()).add(tid)

    tensor("kv_b_weight", [512, 96, 256], ["w_uk", "w_uv"], stored=[24576, 512])
    stores[P + "kv_b_weight.storage"] = dict(
        category="weight", capacity=dict(status="known", unit="B", value=25165824)
    )
    tensor("q_nope", [1, 1, 96, 128], ["q_absorb"], storage="q_b_proj.out", stored=[96, 128])
    ts[P + "q_nope.out"]["evidence"] = [dict(explanation="行跨度 384 B")]
    tensor("pv", [1, 1, 96, 512], ["v_expand"])
    tensor("flatten", [1, 1, 12288], ["gate_mul"], storage="v_expand.out")
    nodes[P + "flatten"] = "reshape"
    for role, w, k, n, dest in [
        ("q_absorb", "w_uk", 128, 512, "q_concat"),
        ("v_expand", "w_uv", 512, 128, "flatten"),
    ]:
        nodes[P + role] = "batched_matmul"
        nodes[P + w] = "weight_view"
        tensor(w, [96, k, n], [role], storage="kv_b_weight", stored=[96, k, n])
        tensor(role, [1, 1, 96, n], [dest])
        stores[P + role + ".out.storage"] = dict(
            category="activation", capacity=dict(status="unknown")
        )
        metrics[P + role, "macs"] = metric(6291456, True)
        metrics[P + role, "flops"] = {**metric(12582912, True), "unit": "FLOPs"}
    inputs[P + "gate_mul"].add(P + "output_sigmoid.out")
    inputs[P + "q_concat"].add(P + "q_shared.out")
    for role, read, write, formula in [
        ("q_concat", 110592, 110592, CACHE),
        ("pv", 0, 98496, CACHE),
        ("q_absorb", 12607488, 98304, PROJECTION),
        ("v_expand", 12681216, 24576, PROJECTION),
        ("w_uk", 0, 0, None),
        ("w_uv", 0, 0, None),
    ]:
        for field, v in (("logical_read", read), ("logical_write", write)):
            metrics[P + role, field] = dict(
                status="known", unit="B", value=v, known_subtotal=None, formula_ref=formula
            )
    for field, v in (("logical_read", 49152), ("logical_write", 24576)):
        metrics[P + "flatten", field] = metric(None)
        metrics[P + "gate_mul", field] = metric(v)
    return ts, stores, aliases, inputs, metrics, nodes


def test_projection_credits():
    q, v = check_layer(92, *fixture())
    assert q["allocation_B"] == 98304 and v["allocation_B"] == 24576
    assert q["input_stride_B"] == 384 and q["output_stride_B"] == 1024
    assert v["input_stride_B"] == 1024 and v["output_stride_B"] == 256
    assert v["logical_read_B"] == 12582912 + 98304
    assert "flatten.out" in v["aliases"]
    assert q["macs"] == v["macs"] == 6291456


@pytest.mark.parametrize(
    "fault",
    [
        "weight_alias",
        "weight_type",
        "storage",
        "charge",
        "lse",
        "pv",
        "alias",
        "duplicate",
        "transpose",
        "stride",
        "input",
        "consumer",
        "format",
        "mac",
        "formula",
        "capacity",
    ],
)
def test_reject_drift(fault):
    ts, stores, aliases, inputs, metrics, nodes = fixture()
    if fault == "weight_alias":
        aliases[P + "kv_b_weight.storage"].remove(P + "w_uv.out")
    elif fault == "weight_type":
        ts[P + "w_uv.out"]["storage_dtype"]["value"] = "FP32"
    elif fault == "storage":
        ts[P + "flatten.out"]["storage_id"] = P + "flatten.out.storage"
    elif fault == "charge":
        metrics[P + "q_absorb", "logical_read"]["value"] += 12288
    elif fault == "lse":
        metrics[P + "v_expand", "logical_read"]["value"] += 192
    elif fault == "pv":
        metrics[P + "pv", "logical_write"]["value"] -= 192
    elif fault == "alias":
        aliases[P + "q_absorb.out.storage"].add(P + "q_concat.out")
    elif fault == "duplicate":
        metrics[P + "flatten", "logical_write"] = metric(24576)
    elif fault == "transpose":
        ts[P + "w_uv.out"]["shape"]["value"] = [96, 128, 512]
    elif fault == "stride":
        ts[P + "q_nope.out"]["evidence"][0]["explanation"] = "行跨度 256 B"
    elif fault == "input":
        inputs[P + "v_expand"].add(P + "lse.out")
    elif fault == "consumer":
        ts[P + "v_expand.out"]["consumers"] = [P + "gate_mul"]
    elif fault == "format":
        ts[P + "q_absorb.out"]["accumulation_dtype"]["value"] = "FP32"
    elif fault == "mac":
        metrics[P + "v_expand", "macs"]["value"] *= 2
    elif fault == "formula":
        metrics[P + "v_expand", "logical_read"]["formula_ref"] = CACHE
    else:
        stores[P + "kv_b_weight.storage"]["capacity"]["value"] *= 2
    with pytest.raises(ValueError):
        check_layer(92, ts, stores, aliases, inputs, metrics, nodes)
