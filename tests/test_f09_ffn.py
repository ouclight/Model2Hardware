"""F09-E native evidence, FFN boundaries and shared activation accounting."""

from pathlib import Path

import pytest

from evals.m2.audit_f09_ffn import buffers, evidence, inspect_output, targets


def test_verified_situ():
    refs = evidence(Path("sources"))
    assert set(refs["physical_weight_shapes"]) == {
        (67584, 7168),
        (12288, 7168),
        (7168, 33792),
        (3584, 7168),
    }


def rows(i):
    return [dict(**r, slice_B=2 * r["n"]) for r in targets(i)]


@pytest.mark.parametrize(
    ("i", "half", "single"), [(0, 67584, 14336), (1, 12288, 7168), (92, 12288, 7168)]
)
def test_payload(i, half, single):
    group = rows(i)
    assert [r["offset_B"] for r in group] == [0, half, 0]
    a, b = sorted(buffers(group), key=lambda r: r["logical_outputs"])
    assert a["payload_B"] == single
    assert b["payload_B"] == 2 * half
    assert b["write_owner"] == group[0]["node"]
    assert b["physical_shape"] == [1, half]


@pytest.mark.parametrize(
    "fault",
    ["overlap", "gap", "owner", "layer", "input", "capacity", "duplicate", "missing", "swap"],
)
def test_invalid_partition(fault):
    group = rows(92)
    g, u, _ = group
    if fault == "overlap":
        u["offset_B"] = 0
    elif fault == "gap":
        u["offset_B"] += 2
    elif fault == "owner":
        u["owner"] = u["node"]
    elif fault == "layer":
        u["layer"] = 91
    elif fault == "input":
        u["source"] = "wrong"
    elif fault == "capacity":
        g["buffer_B"] *= 2
    elif fault == "duplicate":
        group.append(u)
    elif fault == "missing":
        group.pop(0)
    else:
        group[:2] = [u, g]
    with pytest.raises(ValueError):
        buffers(group)


@pytest.mark.parametrize(
    "fault",
    [
        "shape",
        "checkpoint",
        "consumer",
        "alias",
        "collision",
        "dtype",
        "second_write",
        "second_read",
    ],
)
def test_shared_up(fault):
    row = list(targets(1))[1]
    key = row["node"]
    x, w, y = row["source"] + ".out", key + ".weight", key + ".out"
    sid = y + ".storage"
    weight_id = key.removesuffix("up_proj") + "gate_up_proj.weight.storage"
    nodes = {key: dict(operator="matmul", support="represented")}
    tensors = {
        x: dict(id=x, producer=row["source"], shape=dict(value=[1, 1, 7168])),
        w: dict(
            id=w,
            role="weight",
            consumers=[key],
            storage_id=weight_id,
            shape=dict(value=[7168, 6144]),
            stored_shape=dict(value=[6144, 7168]),
            storage_dtype=dict(value="BF16"),
        ),
        y: dict(
            producer=key,
            role="intermediate",
            consumers=[row["consumer"]],
            shape=dict(value=[1, 1, 6144]),
            storage_id=sid,
            **{
                k: dict(value=None)
                for k in ("storage_dtype", "compute_dtype", "accumulation_dtype", "stored_shape")
            },
        ),
    }
    stores = {
        sid: dict(category="activation", capacity=dict(status="unknown")),
        weight_id: dict(capacity=dict(value=176160768)),
    }
    aliases = {weight_id: 2, sid: 1}
    metrics = {}
    for f, unit, value, sub in [
        ("macs", "MAC", 44040192, None),
        ("flops", "FLOPs", 88080384, None),
        ("resident_capacity", "B", None, 176160768),
        ("logical_read", "B", None, 88080384),
        ("logical_write", "B", None, None),
    ]:
        metrics[key, f] = dict(
            unit=unit,
            status="known" if value else ("incomplete" if sub else "unknown"),
            value=value,
            known_subtotal=sub,
        )
    args = row, nodes, tensors, stores, aliases, {key: {x, w}}, metrics
    result = inspect_output(*args)
    assert result["stored_shape"] == [1, 6144] and result["slice_B"] == 12288
    assert result["accumulation_dtype"] is result["compute_dtype"] is None
    if fault == "shape":
        tensors[x]["shape"]["value"][-1] = 3584
    elif fault == "checkpoint":
        tensors[w]["stored_shape"]["value"].reverse()
    elif fault == "consumer":
        tensors[y]["consumers"] = ["gate"]
    elif fault == "alias":
        aliases[sid] += 1
    elif fault == "collision":
        stores[row["candidate_storage"]] = stores[sid]
    elif fault == "dtype":
        tensors[y]["compute_dtype"]["value"] = "FP32"
    elif fault == "second_write":
        metrics[key, "logical_write"].update(status="incomplete", known_subtotal=12288)
    else:
        metrics[key, "logical_read"]["known_subtotal"] += 14336
    with pytest.raises(ValueError):
        inspect_output(*args)
