"""F09-E product checks against the independent v11 FFN audit layout."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from evals.m2.audit_f09_ffn import PHASE, targets
from model2hardware.ffn_storage import apply_ffn_storage, ffn_evidence, verify_ffn_parameters
from model2hardware.runtime_profile import FFN_SPEC, FFNProfile, load_runtime_baseline


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_ffn_profile(mode, tmp_path):
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_ffn_{mode}.json"))
    assert isinstance(p.activation, FFNProfile)
    assert p.activation.plan.endswith(f"ffn_{mode}_v12")
    e = ffn_evidence(Path("sources"), p.activation)
    assert e.reference == FFN_SPEC and "Gate、Up" in e.explanation
    with pytest.raises((ValueError, OSError)):
        ffn_evidence(tmp_path, p.activation)
    for key in (
        "ffn_storage_case",
        "projection_storage_case",
        "merge_storage_case",
        "activation_case",
    ):
        with pytest.raises(ValueError):
            replace(p, settings=tuple(r for r in p.settings if r[0] != key)).validate()


@pytest.mark.parametrize("fault", ["bias", "shape", "dtype", "beta", "ignore", "header", "packed"])
def test_ffn_weights(fault):
    q = dict(ignore=["re:.*mlp.*", "re:.*shared_experts.*"])
    cfg = dict(
        quantization_config=q,
        hidden_size=7168,
        intermediate_size=33792,
        moe_intermediate_size=3072,
        num_shared_experts=2,
        routed_expert_hidden_size=3584,
        hidden_act="situ",
        activation_situ_beta=4,
        activation_situ_linear_beta=25,
        first_k_dense_replace=1,
    )
    entries = {}
    for i in range(93):
        for r in targets(i):
            name = r["checkpoint"]
            entries[name] = Obj(
                name=name,
                header="valid",
                shape=(r["n"], r["k"]),
                dtype="BF16",
                nbytes=2 * r["n"] * r["k"],
            )
    cp = Obj(entries=entries, files={"valid"})
    verify_ffn_parameters(cfg, cp)
    if fault == "bias":
        entries[name.removesuffix("weight") + "bias"] = Obj()
    elif fault == "packed":
        entries[name + "_packed"] = Obj()
    elif fault == "beta":
        cfg["activation_situ_beta"] = 3
    elif fault == "ignore":
        q["ignore"] = []
    else:
        setattr(entries[name], fault, None)
    with pytest.raises(ValueError):
        verify_ffn_parameters(cfg, cp)


def graph():
    nodes = []
    tensors = {}
    stores = {}
    metrics = {}

    def link(key, user):
        tensors.setdefault(key, Obj(id=key, storage_id=key, consumers=[])).consumers.append(user)
        return tensors[key]

    def charge(key, field, value):
        unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
        m = Obj(
            unit=unit,
            status="known" if unit != "B" else ("unknown" if value is None else "incomplete"),
            value=value if unit != "B" else None,
            known_subtotal=value if unit == "B" else None,
        )
        metrics[key, field] = Obj(node_id=key, name=field, metric=m)

    for i in range(93):
        ffn = f"{PHASE}.layer.{i:03d}.ffn."
        for r in targets(i):
            key, k, n = r["node"], r["k"], r["n"]
            nodes.append(Obj(id=key, operator="matmul", support="represented"))
            x = link(r["source"] + ".out", key)
            x.producer = r["source"]
            x.shape = Obj(value=[1, 1, k])
            w = link(key + ".weight", key)
            w.role = "weight"
            w.storage_id = r["candidate_storage"].replace(".out.", ".weight.")
            w.shape = Obj(value=[k, n])
            w.stored_shape = Obj(value=[n, k])
            w.storage_dtype = Obj(value="BF16")
            stores[w.storage_id] = Obj(id=w.storage_id, capacity=Obj(value=k * r["buffer_B"]))
            y = link(key + ".out", r["consumer"])
            y.producer = key
            y.storage_id = y.id + ".storage"
            y.role = "intermediate"
            y.shape = Obj(value=[1, 1, n])
            y.stored_shape = y.storage_dtype = y.compute_dtype = y.accumulation_dtype = Obj(
                value=None
            )
            stores[y.storage_id] = Obj(
                id=y.storage_id, category="activation", capacity=Obj(status="unknown")
            )
            charge(key, "macs", k * n)
            charge(key, "flops", 2 * k * n)
            charge(key, "resident_capacity", k * r["buffer_B"])
            owner = key == r["owner"]
            charge(key, "logical_read", 2 * k * n + 2 * k * owner)
            charge(key, "logical_write", r["buffer_B"] if owner else None)
        situ = ffn + ("shared." if i else "") + "situ.cast_back"
        charge(situ, "logical_read", 24576 if i else 135168)
        charge(situ, "logical_write", 12288 if i else 67584)
        if i:
            link(ffn + "router.topk.out", ffn + "selected_experts.dispatch")
            charge(ffn + "selected_experts.gate_proj", "logical_read", 7168)
    link(PHASE + ".layer.000.residual.add.out", PHASE + ".layer.001.pre_attention.sources")
    charge(PHASE + ".layer.001.pre_attention.cast_back", "logical_read", 43008)
    return (
        Obj(nodes=nodes, tensors=list(tensors.values()), storages=list(stores.values())),
        Obj(metrics=list(metrics.values())),
        PHASE,
        Obj(reference=FFN_SPEC, status="conditional"),
    )


def test_ffn_storage():
    args = graph()
    ir, analysis = args[:2]
    before = repr(analysis)
    apply_ffn_storage(*args)
    assert repr(analysis) == before
    ts = {t.id: t for t in ir.tensors}
    capacities = {
        s.id: s.capacity.value for s in ir.storages if getattr(s, "category", None) == "activation"
    }
    assert len(capacities) == 186 and sum(capacities.values()) == 3069952
    for i in range(93):
        for r in targets(i):
            t = ts[r["node"] + ".out"]
            assert t.storage_id == r["candidate_storage"]
            assert capacities[t.storage_id] == r["buffer_B"]
            assert t.stored_shape.value == [1, r["n"]] and t.shape.value == [1, 1, r["n"]]
            assert t.storage_dtype.value == "BF16"
            assert t.compute_dtype.value is t.accumulation_dtype.value is None
            a = r["offset_B"]
            assert f"[{a}, {a + 2 * r['n']}) B" in t.evidence[0].explanation


@pytest.mark.parametrize(
    "fault", ["collision", "consumer", "alias", "write", "input", "order", "dtype", "evidence"]
)
def test_ffn_reject_before_mutation(fault):
    args = graph()
    ir, analysis, _, e = args
    gate, up, _ = targets(92)
    ts = {t.id: t for t in ir.tensors}
    t = ts[up["node"] + ".out"]
    if fault == "collision":
        ir.storages.append(Obj(id=up["candidate_storage"]))
    elif fault == "consumer":
        t.consumers.append("extra")
    elif fault == "alias":
        t.storage_id = ts[gate["node"] + ".out"].storage_id
    elif fault == "write":
        next(
            m.metric
            for m in analysis.metrics
            if m.node_id == up["node"] and m.name == "logical_write"
        ).known_subtotal = 12288
    elif fault == "input":
        ts[up["node"] + ".weight"].shape.value.reverse()
    elif fault == "order":
        t.consumers = [gate["consumer"]]
    elif fault == "dtype":
        t.compute_dtype = Obj(value="FP32")
    else:
        e.status = "unknown"
    before = repr(ir)
    with pytest.raises(ValueError):
        apply_ffn_storage(*args)
    assert repr(ir) == before
