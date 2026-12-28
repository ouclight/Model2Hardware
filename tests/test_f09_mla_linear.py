"""F09-H: distinguish a packed weight from split activation outputs."""

from collections import defaultdict

import pytest

from evals.m2.audit_f09_mla_linear import PHASE, VIEWS, check_layer, dispatch, partitions
from tests.test_f09_remaining import metric

LAYER = PHASE + ".layer.092."
P = LAYER + "attention."


def test_nested_partitions():
    partitions(VIEWS)
    for role, first, last in [
        ("q_nope", (0, 256), (36480, 36736)),
        ("q_shared", (256, 384), (36736, 36864)),
    ]:
        _, rows, start, width, stride = VIEWS[role]
        assert (start, start + width) == first
        assert tuple(v + (rows - 1) * stride for v in first) == last


@pytest.mark.parametrize(
    "role,field,value",
    [
        ("kv_shared", 2, 4095),
        ("kv_shared", 2, 4097),
        ("q_nope", 1, 95),
        ("q_shared", 4, 128),
        ("q_heads", 3, 192),
        ("kv_a_proj", 0, "g_proj"),
        ("q_shared", 2, 24576),
        ("kv_latent", 3, 1152),
    ],
)
def test_bad_slice(role, field, value):
    views = VIEWS.copy()
    spec = list(views[role])
    spec[field] = value
    views[role] = tuple(spec)
    with pytest.raises(ValueError):
        partitions(views)


def test_device_tables():
    source = """
KIMI_K3_PROJECTIONS: dict = {(2112,7168): ProjectionSpec(2112,7168,_M1_TO_16)}
KIMI_K3_PROJECTIONS_SM100: dict={(2112,7168): ProjectionSpec(2112,7168,(),((1,_cute(1,224,3,2)),))}
KIMI_K3_PROJECTIONS_SM90: dict = {(2112,7168): _sm90_spec(2112,7168,(),((224,2,4,8),))}
"""
    assert dispatch(source) == dict(
        SM90="cute", SM100="cute", SM103="dsv3_fused_a", SM107="dsv3_fused_a"
    )
    for bad in [
        source.replace("2112", "1536"),
        source.replace("224", "128"),
        source.replace("{(2112", "{(12288,7168):None,(2112"),
    ]:
        with pytest.raises(ValueError):
            dispatch(bad)


def fixture():
    ts, stores, aliases, inputs, metrics, nodes = {}, {}, defaultdict(set), {}, {}, {}
    for role, dims, users in [
        ("q_a_proj", [1536], "q_norm.square q_norm.normalize"),
        ("kv_a_proj", [576], "kv_latent kv_shared"),
        ("kv_latent", [512], "kv_norm.square kv_norm.normalize"),
        ("kv_shared", [64], "kv_concat"),
        ("g_proj", [12288], "output_sigmoid"),
        ("q_b_proj", [18432], "q_heads"),
        ("q_heads", [96, 192], "q_nope q_shared"),
        ("q_nope", [96, 128], "q_absorb"),
        ("q_shared", [96, 64], "q_concat"),
        ("o_proj", [7168], ""),
    ]:
        key = P + role
        sid = (P + "q_b_proj" if role == "q_heads" else key) + ".out.storage"
        aliases[sid].add(key + ".out")
        stores[sid] = dict(category="activation", capacity=dict(status="unknown"))
        ts[key + ".out"] = dict(
            producer=key,
            shape=dict(value=[1, 1, *dims]),
            storage_id=sid,
            consumers=[P + x for x in users.split()] or [LAYER + "attention_prefix.add"],
            storage_dtype=dict(value=None),
            stored_shape=dict(value=None),
            compute_dtype=dict(value=None),
            accumulation_dtype=dict(value=None),
        )
    for role, k, r, w in [
        ("q_a_proj", 7168, 22034432, 4224),
        ("kv_a_proj", 7168, 8257536, None),
        ("g_proj", 7168, 176175104, 24576),
        ("q_b_proj", 1536, 56626176, 36864),
        ("o_proj", 12288, 176185344, 14336),
    ]:
        key = P + role
        nodes[key] = "matmul"
        src = {"q_b_proj": P + "q_norm.affine", "o_proj": P + "gate_mul"}.get(
            role, LAYER + "pre_attention.cast_back"
        )
        ts[src + ".out"] = dict(shape=dict(value=[1, 1, k]))
        inputs[key] = {src + ".out", key + ".weight"}
        n = ts[key + ".out"]["shape"]["value"][-1]
        bank = "fused_qkv_a_g_proj" if k == 7168 else role
        ts[key + ".weight"] = dict(
            role="weight",
            storage_id=P + bank + ".weight.storage",
            shape=dict(value=[k, n]),
            stored_shape=dict(value=[n, k]),
            storage_dtype=dict(value="BF16"),
        )
        metrics[key, "macs"] = metric(k * n, True)
        metrics[key, "flops"] = {**metric(2 * k * n, True), "unit": "FLOPs"}
        metrics[key, "logical_read"] = metric(r)
        metrics[key, "logical_write"] = metric(w)
    for role, src in [
        ("q_heads", "q_b_proj"),
        ("q_nope", "q_heads"),
        ("q_shared", "q_heads"),
        ("kv_latent", "kv_a_proj"),
        ("kv_shared", "kv_a_proj"),
    ]:
        nodes[P + role] = "reshape" if role == "q_heads" else "slice"
        inputs[P + role] = {P + src + ".out"}
        for field in ("logical_read", "logical_write"):
            metrics[P + role, field] = metric(None)
    inputs[P + "gate_mul"] = {P + "flatten.out", P + "output_sigmoid.out"}
    inputs[P + "output_sigmoid"] = {P + "g_proj.out"}
    inputs[P + "kv_concat"] = {P + "kv_norm.affine.out", P + "kv_shared.out"}
    for role, r, w in [
        ("output_sigmoid", None, None),
        ("gate_mul", 49152, 24576),
        ("q_norm.affine", 6144, 3072),
        ("kv_norm.affine", 2048, 1024),
    ]:
        metrics[P + role, "logical_read"] = metric(r)
        metrics[P + role, "logical_write"] = metric(w)
    return ts, stores, aliases, inputs, metrics, nodes


def test_split_and_owners():
    ts, stores, aliases, inputs, metrics, nodes = fixture()
    rows = check_layer(92, ts, stores, aliases, inputs, metrics, nodes, "fused")
    owners = {r["candidate_storage"]: r["allocation_B"] for r in rows}
    assert sorted(owners.values()) == [4224, 14336, 24576, 36864]
    assert sum(owners.values()) == 80000
    for field in ("logical_read", "logical_write"):
        metrics[P + "output_sigmoid", field] = metric(24576)
    assert check_layer(92, ts, stores, aliases, inputs, metrics, nodes, "materialized") == rows


@pytest.mark.parametrize(
    "fault",
    [
        "gate",
        "kv_write",
        "input",
        "weight",
        "alias",
        "mac",
        "dtype",
        "sid",
        "sigmoid",
        "sink",
        "slice",
    ],
)
def test_reject_drift(fault):
    ts, stores, aliases, inputs, metrics, nodes = fixture()
    if fault == "gate":
        metrics[P + "q_a_proj", "logical_write"] = metric(28800)
    elif fault == "kv_write":
        metrics[P + "kv_a_proj", "logical_write"] = metric(1152)
    elif fault == "input":
        inputs[P + "o_proj"] = {P + "flatten.out", P + "o_proj.weight"}
    elif fault == "weight":
        ts[P + "g_proj.weight"]["storage_id"] = P + "g_proj.weight.storage"
    elif fault == "alias":
        aliases[P + "q_b_proj.out.storage"].remove(P + "q_heads.out")
    elif fault == "mac":
        metrics[P + "g_proj", "macs"]["value"] *= 2
    elif fault == "dtype":
        ts[P + "q_b_proj.out"]["compute_dtype"]["value"] = "BF16"
    elif fault == "sid":
        stores[P + "fused_qkv_a_proj.out.storage"] = {}
    elif fault == "sigmoid":
        metrics[P + "output_sigmoid", "logical_write"] = metric(24576)
    elif fault == "sink":
        ts[P + "o_proj.out"]["consumers"] = []
    else:
        inputs[P + "q_nope"] = {P + "q_b_proj.out"}
    with pytest.raises(ValueError):
        check_layer(92, ts, stores, aliases, inputs, metrics, nodes, "fused")
