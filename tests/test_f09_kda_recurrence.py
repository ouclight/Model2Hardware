"""F09-K: packed Decode ownership, V partitions and the two distinct reductions."""

from collections import defaultdict
from pathlib import Path

import pytest

from evals.m2.audit_f09_kda_recurrence import COPY, PHASE, REGION, check_layer, kernel_sites, tiles
from model2hardware.kda_access import _members
from model2hardware.snapshots import RUNTIME_RECURRENCE
from model2hardware.source_ids import RUNTIME_COMMIT
from tests.test_f09_remaining import metric

A = PHASE + ".layer.000.attention."
P = A + "recurrence."


def test_tile_coverage():
    rows = tiles()
    assert len(rows) == 384
    # Each program owns a disjoint span of V, with the complete K reduction.
    for index, r in enumerate(rows):
        h, b = divmod(index, 4)
        assert (r["head"], r["v_block"]) == (h, b)
        assert (r["v_start"], r["v_end"]) == (32 * b, 32 * (b + 1))
        assert r["k_width"] == 128
        assert r["state_offset_B"] == index * 16384 and r["state_span_B"] == 16384
        assert r["output_offset_B"] == index * 64 and r["output_span_B"] == 64
    assert sum(r["macs_per_matvec"] for r in rows) == 1572864


@pytest.mark.parametrize("change", ["prediction", "axis", "store", "extra", "slot", "update"])
def test_kernel_rejects_wrong_dataflow(change):
    raw = (Path("sources/runtimes/vllm") / RUNTIME_COMMIT / RUNTIME_RECURRENCE).read_text()
    assert len(kernel_sites(raw)) == 5
    a, b = {
        "prediction": ("b_state * b_k[None, :]", "b_state * b_q[None, :]"),
        "slot": ("state_idx <= 0", "state_idx < 0"),
        "update": ("b_state += b_v", "b_state -= b_v"),
        "axis": ("axis=1", "axis=0"),
        "store": ("tl.store(p_state,", "tl.store(p_out,"),
        "extra": ("b_out = tl.sum(b_state", "tl.store(tmp, b_state)\n    b_out = tl.sum(b_state"),
    }[change]
    prefix, packed = raw.split("def fused_recurrent_kda_packed_decode_kernel(")
    assert a in packed
    with pytest.raises(ValueError):
        kernel_sites(
            prefix + "def fused_recurrent_kda_packed_decode_kernel(" + packed.replace(a, b)
        )


def fixture():
    ts, stores, aliases, inputs, metrics, nodes = {}, {}, {}, {}, {}, {}
    users = defaultdict(list)

    def output(tid, dims, dtype=None, stored=None):
        ts[tid] = dict(
            shape=dict(value=dims),
            producer=tid.removesuffix(".out"),
            consumers=users[tid],
            storage_id=tid + ".storage",
            storage_dtype=dict(value=dtype),
            stored_shape=dict(value=stored),
            compute_dtype=dict(value="FP32"),
            accumulation_dtype=dict(value=None),
        )

    for member in _members(A[:-1], 96, 128):
        key = member.id
        nodes[key] = member.operator
        inputs[key] = set(member.inputs)
        for tid in member.inputs:
            users[tid].append(key)
        output(member.output, list(member.shape))
        for field in ("logical_read", "logical_write"):
            metrics[key, field] = dict(
                status="known", value=0, unit="B", known_subtotal=None, formula_ref=REGION
            )
    for name, size in [
        ("q_l2.cast", 24576),
        ("k_l2.cast", 24576),
        ("error", 24576),
        ("state_float", 6291460),
    ]:
        metrics[P + name, "logical_read"]["value"] = size
    metrics[A + "recurrent_write", "logical_write"]["value"] = 6291456
    for c in "qkv":
        output(A + "convolution." + c + ".out", [1, 1, 96, 128], "BF16")
    sid = A + "recurrent.storage"
    aliases[sid] = {A + "recurrent.before", A + "recurrent_write.out"}
    for tid in aliases[sid]:
        output(tid, [1, 96, 128, 128], "FP32", [96, 128, 128])
        ts[tid]["storage_id"] = sid
    stores[sid] = dict(
        category="persistent_state", capacity=dict(status="incomplete", known_subtotal=6291456)
    )
    cast = P + "cast_back"
    ts[cast + ".out"]["storage_dtype"]["value"] = "BF16"
    aliases[cast + ".out.storage"] = {cast + ".out", A + "output_gated.out", A + "flatten.out"}
    stores[cast + ".out.storage"] = dict(capacity=dict(status="unknown"))
    for field, size in (("logical_read", 24576), ("logical_write", 49152)):
        metrics[cast, field] = {**metric(size), "formula_ref": COPY}
    for role in ("prediction", "readout"):
        key = P + role
        sid = key + ".out.storage"
        aliases[sid] = {key + ".out"}
        stores[sid] = dict(category="activation", capacity=dict(status="unknown"))
        metrics[key, "macs"] = metric(1572864, True)
        metrics[key, "flops"] = {**metric(3145728, True), "unit": "FLOPs"}
    return ts, stores, aliases, inputs, metrics, nodes


def test_internal_reductions():
    pred, out = check_layer(0, *fixture())
    assert pred["state_input"] == P + "state_decay.out" and pred["consumer"] == P + "error"
    assert out["state_input"] == P + "update.out" and out["consumer"] == P + "cast_back"
    for row in (pred, out):
        assert row["compute_dtype"] == "FP32"
        assert row["storage_dtype"] is row["accumulation_dtype"] is None
        assert row["independent_write_B"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "key",
        "alias",
        "acc",
        "dtype",
        "copy",
        "index",
        "cast",
        "state",
        "consumer",
        "write",
        "macs",
        "capacity",
        "reuse",
    ],
)
def test_conflict(fault):
    data = fixture()
    ts, stores, aliases, inputs, m, _ = data
    if fault == "order":
        inputs[P + "readout"] = {P + "state_decay.out", P + "q_scale.out"}
    elif fault == "key":
        inputs[P + "prediction"] = {P + "state_decay.out", P + "q_scale.out"}
    elif fault == "alias":
        aliases[P + "readout.out.storage"].add(P + "cast_back.out")
    elif fault == "acc":
        ts[P + "prediction.out"]["accumulation_dtype"]["value"] = "FP32"
    elif fault == "dtype":
        ts[P + "readout.out"]["storage_dtype"]["value"] = "BF16"
    elif fault == "copy":
        m[P + "cast_back", "logical_write"]["known_subtotal"] = 24576
    elif fault == "index":
        m[P + "state_float", "logical_read"]["value"] -= 4
    elif fault == "cast":
        ts[P + "cast_back.out"]["storage_dtype"]["value"] = "FP32"
    elif fault == "state":
        m[A + "recurrent_write", "logical_write"]["value"] = 0
    elif fault == "consumer":
        ts[P + "update.out"]["consumers"].remove(A + "recurrent_write")
    elif fault == "write":
        m[P + "readout", "logical_write"]["value"] = 24576
    elif fault == "macs":
        m[P + "prediction", "macs"]["value"] *= 4
    elif fault == "capacity":
        stores[P + "prediction.out.storage"]["capacity"]["status"] = "known"
    else:
        aliases[P + "cast_back.out.storage"].remove(A + "flatten.out")
    with pytest.raises(ValueError):
        check_layer(0, *data)
