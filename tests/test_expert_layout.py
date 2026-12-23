"""Small independent checks of Marlin storage arithmetic and mapping failures."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.expert_layout import (
    banks,
    check_selection,
    inventory,
    marlin_layout,
    verify_config,
)
from model2hardware.weight_binding import Binding, Part


def test_scales_are_not_bf16_copies():
    weight, scale = marlin_layout(128, 64, 3, 2)
    assert weight["load_shape"] == [3, 128, 32]
    assert weight["shape"] == [3, 4, 256]
    assert weight["dtype"] == "INT32"
    assert scale["load_shape"] == [3, 128, 2]
    assert scale["shape"] == [3, 2, 128]
    assert scale["dtype"] == "float8_e8m0fnu"
    assert [r["bank_bytes"] for r in (weight, scale)] == [12288, 768]
    assert [r["selected_payload_bytes"] for r in (weight, scale)] == [8192, 512]


@pytest.mark.parametrize(
    "args", [(63, 32, 2, 1), (64, 48, 2, 1), (64, 32, 1, 2), (64, 32, 1, 0), (64, 32, 1, True)]
)
def test_invalid_layout(args):
    with pytest.raises(ValueError):
        marlin_layout(*args)


@pytest.mark.parametrize(
    "fault", ["duplicate", "extra", "dtype", "size", "shape", "header", "missing"]
)
def test_inventory_rejects_incomplete_or_duplicate_headers(fault):
    key = "language_model.test"
    entry = WeightEntry(key, (4, 16), "U8", 0, 64, "fixture")
    entries = {key: entry}
    bindings = [Binding("t", (4, 16), (Part(key, (4, 16), "U8"),), "fixture")]
    ck = Checkpoint(entries, {"fixture": object()}, 64)
    assert inventory(bindings, ck)[0]["checkpoint_bytes"] == 64
    if fault == "duplicate":
        bindings *= 2
    elif fault == "extra":
        entries[key + "2"] = replace(entry, name=key + "2")
    elif fault == "missing":
        entries.clear()
    else:
        changes = {
            "dtype": {"dtype": "I8"},
            "size": {"end": 63},
            "shape": {"shape": (16, 4)},
            "header": {"header": "other"},
        }
        entries[key] = replace(entry, **changes[fault])
    with pytest.raises(ValueError):
        inventory(bindings, ck)


def expert_parts():
    parts = []
    for i in range(1, 93):
        for w, name in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            for suffix, size in (("weight_packed", 4932501504), ("weight_scale", 308281344)):
                parts.append(
                    dict(
                        source=f"language_model.model.layers.{i}.block_sparse_moe.experts.{{expert}}.{w}.{suffix}",
                        tensor=f"decode.layer.{i:03d}.ffn.selected_experts.{name}_bank",
                        count=896,
                        checkpoint_bytes=size,
                    )
                )
    return parts


def test_fused_storage_unique_and_complete():
    parts = expert_parts()
    rows = banks("decode", parts)
    assert len({(r["layer"], r["parameter"]) for r in rows}) == 368
    assert sum(r["bank_bytes"] for r in rows) == 1446456066048
    assert sum(r["selected_payload_bytes"] for r in rows) == 25829572608
    assert rows[0]["sources"] == [parts[0]["source"], parts[2]["source"]]
    with pytest.raises(ValueError):
        banks("decode", parts[:-1])
    with pytest.raises(ValueError):
        banks("decode", parts + [parts[-1]])
    parts[0]["tensor"] = parts[2]["tensor"]
    with pytest.raises(ValueError):
        banks("decode", parts)


def expert_graph():
    obj = SimpleNamespace
    nodes = []
    tensors = []
    for layer in range(1, 93):
        root = f"decode.layer.{layer:03d}.ffn."
        router = root + "router.topk"
        nodes.append(obj(id=router, operator="topk_indices"))
        ids = obj(
            id=router + ".out",
            shape=obj(value=[1, 1, 16]),
            producer=router,
            storage_dtype=obj(value="INT32"),
            consumers=[],
        )
        tensors.append(ids)
        for role in ("gate", "up", "down"):
            prefix = root + "selected_experts." + role
            gather = prefix + "_gather"
            ids.consumers.append(gather)
            nodes.extend(
                [
                    obj(id=gather, operator="gather_weights"),
                    obj(id=prefix + "_format", support="unsupported"),
                ]
            )
            shape = [3072, 3584] if role == "down" else [3584, 3072]
            bank = obj(id=prefix + "_bank", consumers=[gather], shape=obj(value=[896, *shape]))
            tensors.extend(
                [
                    bank,
                    obj(
                        id=gather + ".out",
                        shape=obj(value=[16, *shape]),
                        consumers=[prefix + "_format"],
                    ),
                ]
            )
    return obj(nodes=nodes, tensors=tensors), ids, bank


@pytest.mark.parametrize("fault", ["ids", "bank", "consumer", "format", "topk"])
def test_last_layer_selection(fault):
    graph, ids, bank = expert_graph()
    nodes = graph.nodes
    artifact = SimpleNamespace(ir=graph)
    check_selection(artifact, "decode")
    if fault == "ids":
        ids.consumers.pop()
    elif fault == "bank":
        bank.shape.value[0] = 16
    elif fault == "consumer":
        bank.consumers.append("copy")
    elif fault == "format":
        nodes[-1].support = "represented"
    else:
        ids.shape.value[-1] = 32
    with pytest.raises(ValueError):
        check_selection(artifact, "decode")


def test_quant_group_and_activation():
    weights = dict(
        num_bits=4,
        group_size=32,
        scale_dtype="torch.uint8",
        strategy="group",
        symmetric=True,
        type="float",
    )
    config = dict(
        num_experts=896,
        num_experts_per_token=16,
        routed_expert_hidden_size=3584,
        moe_intermediate_size=3072,
        hidden_act="situ",
        first_k_dense_replace=1,
        moe_layer_freq=1,
        num_hidden_layers=93,
        quantization_config=dict(
            format="mxfp4-pack-quantized", config_groups={"g": {"weights": weights}}
        ),
    )
    verify_config(config)
    for key, value in (
        ("hidden_act", "silu"),
        ("moe_intermediate_size", 3073),
        ("num_experts_per_token", 8),
    ):
        with pytest.raises(ValueError):
            verify_config({**config, key: value})
    weights["group_size"] = 64
    with pytest.raises(ValueError):
        verify_config(config)


@pytest.fixture
def expert_case():
    obj = SimpleNamespace
    ir, _, _ = expert_graph()
    ir.storages = []
    for n in ir.nodes:
        n.parent_id = n.id.rsplit(".", 1)[0]
        n.evidence = []
    for t in ir.tensors:
        t.storage_id = t.id + ".storage"
        if t.id.endswith("_bank"):
            t.role = "weight"
            t.producer = None
            t.storage_dtype = obj(value=None)
            t.stored_shape = obj(value=None)
            t.evidence = []
            ir.storages.append(
                obj(id=t.storage_id, category="weight", capacity=obj(status="unknown"))
            )
        if t.id.endswith("_gather.out"):
            t.producer = t.id.removesuffix(".out")
    return ir, banks("decode", expert_parts()), {}


def test_expert_residency(expert_case):
    from model2hardware.expert_weights import _attach

    ir, rows, extras = expert_case
    added = _attach(ir, "decode", rows, extras, "digest")
    stores = {s.id: s for s in ir.storages}
    ts = {t.id: t for t in ir.tensors}
    assert added == set(stores)
    assert len(stores) == 368
    assert sum(s.capacity.value for s in stores.values()) == 1446456066048
    assert len(extras) == 276
    for i in range(1, 93):
        root = f"decode.layer.{i:03d}.ffn.selected_experts."
        ids = set()
        for role in ("gate", "up", "down"):
            group = "w2" if role == "down" else "w13"
            t = ts[root + role + "_bank"]
            assert t.storage_id == root + group + "_weight.storage"
            assert t.storage_dtype.value is t.stored_shape.value is None
            assert "MXFP4" in t.storage_dtype.reason
            (scale,) = extras[root + role + "_gather"]
            assert scale == root + group + "_weight_scale.storage"
            assert scale in t.evidence[-1].explanation
            ids.update([scale, t.storage_id])
        assert len(ids) == 4
        assert sum(stores[k].capacity.value for k in ids) == 15722348544
    with pytest.raises(ValueError):
        _attach(ir, "decode", rows, extras, "digest")


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "missing_scale",
        "selected",
        "wrong_dtype",
        "wrong_shape",
        "stale",
        "alias",
        "credited",
        "collision",
        "preassigned",
        "parent",
        "edge",
        "producer",
    ],
)
def test_expert_refusal_before_mutation(expert_case, fault):
    from model2hardware.expert_weights import _attach

    ir, rows, extras = expert_case
    root = "decode.layer.092.ffn.selected_experts."
    if fault == "duplicate":
        rows.append(rows[-1])
    elif fault == "missing_scale":
        rows.pop()
    elif fault == "selected":
        rows[-1]["bank_bytes"] = rows[-1]["selected_payload_bytes"]
    elif fault == "wrong_dtype":
        rows[-1]["dtype"] = "BF16"
    elif fault == "wrong_shape":
        rows[-2]["shape"].reverse()
    elif fault == "stale":
        ir.storages.append(SimpleNamespace(id=root + "obsolete", category="weight"))
    elif fault == "alias":
        ir.tensors[-2].storage_id = ir.storages[0].id
    elif fault == "credited":
        ir.storages[-1].capacity.status = "known"
    elif fault == "collision":
        ir.storages.append(
            SimpleNamespace(id=root + "w2_weight_scale.storage", category="activation")
        )
    elif fault == "preassigned":
        extras[root + "down_gather"] = {root + "w2_weight_scale.storage"}
    elif fault == "parent":
        ir.nodes[-2].parent_id = "wrong"
    elif fault == "edge":
        ir.tensors[0].consumers.append(root + "down_gather")
    elif fault == "producer":
        ir.tensors[-1].producer = "wrong"
    with pytest.raises(ValueError):
        _attach(ir, "decode", rows, extras, "digest")
    assert not ir.tensors[1].evidence
    assert not ir.nodes[1].evidence
    assert len(extras) == int(fault == "preassigned")
