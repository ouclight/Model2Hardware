"""F09-M product checks against the independent schedule and per-leaf ledger."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from evals.m2.audit_f09_fusion import ACCESS, PHASE, UNKNOWN, WEIGHT, manifest
from model2hardware import fusion_storage as product
from model2hardware.runtime_profile import FusionProfile, load_runtime_baseline
from tests.test_f09_fusion import traffic


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_profile(mode):
    current = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_fusion_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_down_{mode}.json"))
    assert isinstance(current.activation, FusionProfile)
    assert not isinstance(old.activation, FusionProfile)
    proof = product.fusion_evidence(Path("sources"), current.activation)
    assert old.sha256 in proof.assumptions[0] and "未选择后端" in proof.assumptions[1]
    for field in ("fusion_case", "expert_down_case", "activation_access_case", "mla_sigmoid_case"):
        with pytest.raises(ValueError):
            replace(
                current, settings=tuple(s for s in current.settings if s[0] != field)
            ).validate()
    with pytest.raises(ValueError):
        replace(current, sha256=old.sha256).validate()


def graph():
    leaves, users, regions = manifest()
    by_owner = {r["owner"]: r for r in regions}
    tensors, stores, metrics = {}, {}, []

    def add(key, shape, storage=None, dtype=None, stored=None):
        tid = key + ".out"
        sid = storage or tid + ".storage"
        tensors[key] = Obj(
            id=tid,
            producer=key,
            storage_id=sid,
            consumers=sorted(users[tid]),
            shape=Obj(value=shape),
            stored_shape=Obj(value=stored),
            storage_dtype=Obj(value=dtype),
            evidence=[],
        )
        stores.setdefault(sid, Obj(id=sid, capacity=Obj(status="unknown")))

    def cost(key, field, n, rule):
        metrics.append(Obj(node_id=key, name="logical_" + field, metric=Obj(**traffic(n, rule))))

    for key, s in leaves.items():
        row = by_owner[s["owner"]]
        sid = s["args"][0] + ".storage" if key.endswith(".weights_view") else None
        add(key, s["shape"], sid, "BF16" if key.endswith(".final_attnres.cast_back") else None)
        output = s["role"] == "output"
        cost(
            key,
            "read",
            row["read_B"] if output else s["weight_B"] or None,
            ACCESS if output else WEIGHT if s["weight_B"] else UNKNOWN,
        )
        cost(key, "write", row["write_B"] if output else None, ACCESS if output else UNKNOWN)
        for tid in s["args"]:
            if tid.endswith(".out") and tid[:-4] not in leaves:
                add(tid[:-4], [1, 1, 7168])
    for r in regions[187:]:
        base = r["owner"].removesuffix("situ.cast_back")
        selected = r["family"] == "selected_experts"
        width = {"dense": 33792, "shared": 6144, "selected_experts": 3072}[r["family"]]
        for part in ("gate", "up"):
            add(base + part + "_proj", [], r["backing"], "BF16", [16 if selected else 1, width])
        cost(base + "gate_proj", "write", r["read_B"], ACCESS)
        cost(base + "up_proj", "write", None, UNKNOWN)
        cost(base + "down_proj", "read", r["write_B"] + (0 if selected else width * 14336), ACCESS)
    ir = Obj(
        tensors=list(tensors.values()),
        storages=list(stores.values()),
        nodes=[Obj(id=k, kind="operator") for k in leaves],
    )
    proof = Obj(status="conditional", reference=product.FUSION_SPEC)
    return ir, Obj(metrics=metrics), PHASE, proof


def test_outputs_and_aliases():
    args = graph()
    ir, analysis, *_ = args
    refs = [t.storage_id for t in ir.tensors]
    old = repr(analysis.metrics)
    product.apply_fusion(*args)
    assert refs == [t.storage_id for t in ir.tensors] and repr(analysis.metrics) == old
    ts = {t.producer: t for t in ir.tensors}
    cap = {s.id: s.capacity for s in ir.storages}
    assert sum(c.status == "known" for c in cap.values()) == 372
    for r in manifest()[2]:
        t = ts[r["owner"]]
        assert cap[t.storage_id].value == r["output_B"] and t.storage_dtype.value == "BF16"
        assert str(r["read_B"]) in t.evidence[0].explanation
        assert str(r["write_B"]) in t.evidence[0].explanation
    p = PHASE + ".layer.012.pre_attention."
    assert ts[p + "weights_view"].storage_id == ts[p + "softmax.divide"].storage_id
    assert "保留权重读取" in ts[p + "score_product"].storage_dtype.reason
    assert cap[ts[p + "mix"].storage_id].status == "unknown"
    assert (
        "workspace13"
        in ts[PHASE + ".layer.092.ffn.selected_experts.situ.cast_back"].evidence[0].explanation
    )
    with pytest.raises(ValueError):
        product.apply_fusion(*args)


@pytest.mark.parametrize(
    "change",
    [
        "scope",
        "alias",
        "copy",
        "user",
        "weight",
        "shape",
        "gate",
        "source",
        "second_write",
        "storage",
    ],
)
def test_reject_before_mutation(change):
    args = graph()
    ir, analysis, _, proof = args
    ts = {t.producer: t for t in ir.tensors}
    m = {(x.node_id, x.name): x.metric for x in analysis.metrics}
    base = PHASE + ".layer.092.ffn.selected_experts."
    attn = PHASE + ".layer.012.pre_attention."
    if change == "scope":
        proof.reference = "old"
    if change == "alias":
        ts[attn + "weights_view"].storage_id = "other"
    if change == "copy":
        m[base + "down_proj", "logical_read"].known_subtotal += 98304
    if change == "user":
        ts[base + "situ.gate_mul"].consumers.append("outside")
    if change == "weight":
        m[attn + "score_product", "logical_read"].known_subtotal = 0
    if change == "shape":
        ts[base + "situ.cast_back"].shape.value = [1, 1, 3072]
    if change == "gate":
        ts[base + "gate_proj"].storage_dtype.value = "FP32"
    if change == "source":
        ts[base + "situ.gate_float"].consumers.clear()
    if change == "second_write":
        m[base + "up_proj", "logical_write"].known_subtotal = 98304
    if change == "storage":
        ts[base + "situ.multiply"].stored_shape.value = [16, 3072]
    with pytest.raises(ValueError):
        product.apply_fusion(*args)
    assert all(not t.evidence for t in ir.tensors)
