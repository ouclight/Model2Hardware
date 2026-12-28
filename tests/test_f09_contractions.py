"""Independent projection dimensions and negative checks for F09-D."""

from pathlib import Path

import pytest

from evals.m2.audit_f09_contractions import (
    FIELDS,
    PHASE,
    family,
    projection,
    summarize,
    verify_sources,
)


def test_cuda_mm_receipts():
    refs = verify_sources(Path("sources"))
    assert len(refs["skinny_shapes"]) == 7
    assert refs["torch"] == "2b3ec34829036a65cd9d1398ea72a0167dc37470"


def test_family_split():
    rows = []
    for layer, kind in ((1, "KDA"), (3, "MLA")):
        f = family(f"{PHASE}.layer.{layer:03d}.attention.g_proj", {1})
        assert f == kind + ".g_proj"
        rows.append(
            dict(
                family=f,
                operator="matmul",
                compute_dtype=None,
                storage_dtype="BF16" if layer == 1 else None,
                accumulation_dtype=None,
            )
        )
    assert [r["storage_dtype_unknown"] for r in summarize(rows)] == [0, 1]
    assert family(PHASE + ".layer.000.ffn.down_proj", set()) == "dense.down_proj"
    assert family(PHASE + ".lm_head.projection", set()) == "lm_head.projection"


@pytest.mark.parametrize(
    ("branch", "input_name", "k", "mac", "read"),
    [
        ("shared.down_proj", "shared.situ.cast_back", 6144, 44040192, 88092672),
        ("routed_up_proj", "routed_norm.affine", 3584, 25690112, 51387392),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        "alias",
        "flip",
        "precision",
        "activation",
        "consumer",
        "duplicate",
        "charging",
        "capacity",
        "weight",
    ],
)
def test_branch(branch, input_name, k, mac, read, fault):
    prefix = PHASE + ".layer.092.ffn."
    key = prefix + branch
    merge = prefix + "merge"
    out = key + ".out"
    sid = out + ".storage"
    x = prefix + input_name + ".out"
    w = key + ".weight"
    inputs = {key: {x, w}, merge: {prefix + "shared.down_proj.out", prefix + "routed_up_proj.out"}}
    aliases = {sid: 1}
    tensors = {
        x: dict(shape=dict(value=[1, 1, k]), producer=x[:-4]),
        w: dict(
            role="weight",
            shape=dict(value=[k, 7168]),
            stored_shape=dict(value=[7168, k]),
            storage_dtype=dict(value="BF16"),
        ),
        out: dict(
            shape=dict(value=[1, 1, 7168]),
            producer=key,
            consumers=[merge],
            role="intermediate",
            storage_id=sid,
            **{f: dict(value=None) for f in (*FIELDS, "stored_shape")},
        ),
        merge + ".out": dict(storage_dtype=dict(value="BF16")),
    }
    stores = {sid: dict(category="activation", capacity=dict(status="unknown"))}
    metrics = {
        (key, "macs"): dict(status="known", value=mac, unit="MAC"),
        (key, "flops"): dict(status="known", value=mac * 2, unit="FLOPs"),
    }
    for node, field, amount in [
        (key, "logical_read", read),
        (key, "logical_write", 14336),
        (key, "resident_capacity", 2 * mac),
        (merge, "logical_read", 28672),
        (merge, "logical_write", 14336),
    ]:
        metrics[node, field] = dict(
            status="incomplete", value=None, unit="B", known_subtotal=amount
        )
    args = key, branch, inputs, tensors, stores, aliases, metrics
    row = projection(*args)
    assert row["conditional_storage_dtype"] == "BF16"
    assert row["conditional_stored_shape"] == [1, 7168]
    assert row["compute_dtype"] is row["accumulation_dtype"] is None
    assert row["conditional_payload_B"] == 14336
    if fault == "alias":
        aliases[sid] += 1
    elif fault == "flip":
        tensors[w]["stored_shape"]["value"].reverse()
    elif fault == "precision":
        tensors[out]["compute_dtype"]["value"] = "FP32"
    elif fault == "activation":
        tensors[x]["shape"]["value"][-1] -= 1
    elif fault == "consumer":
        tensors[out]["consumers"] = ["wrong"]
    elif fault == "duplicate":
        inputs[merge] = {out}
    elif fault == "charging":
        metrics[key, "logical_read"]["known_subtotal"] += 14336
    elif fault == "capacity":
        stores[sid]["capacity"]["status"] = "known"
    else:
        tensors[w]["storage_dtype"]["value"] = "FP16"
    with pytest.raises(ValueError):
        projection(*args)
