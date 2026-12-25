import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import mla_attention_storage as product
from model2hardware.runtime_profile import MLAAttentionProfile, load_runtime_baseline
from tests.test_f09_mla_attention import PHASE, P, fixture


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_mla_profile(mode):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_attention_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_bmm_{mode}.json"))
    assert isinstance(profile.activation, MLAAttentionProfile)
    assert not isinstance(old.activation, MLAAttentionProfile)
    evidence = product.mla_attention_evidence(Path("sources"), profile.activation)
    assert old.sha256 in evidence.assumptions[0]
    for key in (
        "mla_attention_case",
        "mla_bmm_case",
        "activation_access_case",
        "mla_sigmoid_case",
    ):
        with pytest.raises(ValueError):
            replace(profile, settings=tuple(s for s in profile.settings if s[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(profile, sha256=old.sha256).validate()


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(product, "LAYERS", (3,))
    ts, stores, _, inputs, metrics, nodes = fixture()
    metrics[P + "cache_read", "logical_read"]["formula_ref"] = product.ADDRESS
    for user, keys in inputs.items():
        for key in keys:
            consumers = ts.setdefault(key, {}).setdefault("consumers", [])
            if user not in consumers:
                consumers.append(user)
    for key, t in ts.items():
        t.setdefault("storage_id", key + ".storage")
        t.setdefault("evidence", [])
        t.setdefault("consumers", [])

    def obj(d):
        return json.loads(json.dumps(d), object_hook=lambda x: Obj(**x))

    ir = Obj(
        tensors=[obj(dict(id=k, **v)) for k, v in ts.items()],
        storages=[obj(dict(id=k, **v)) for k, v in stores.items()],
        nodes=[Obj(id=k, operator=v) for k, v in nodes.items()],
    )
    analysis = Obj(metrics=[Obj(node_id=k, name=f, metric=obj(m)) for (k, f), m in metrics.items()])
    return ir, analysis, PHASE, product.note("test"), 5760


def test_only_latent_is_materialized(graph):
    ir, analysis, *_ = graph
    before = deepcopy(analysis)
    stores = {s.id: s for s in ir.storages}
    ts = {t.id: t for t in ir.tensors}
    product.apply_mla_attention(*graph)
    assert before == analysis and list(stores) == [s.id for s in ir.storages]
    q, pv = ts[P + "qk.out"], ts[P + "pv.out"]
    assert q.shape.value == [1, 1, 96, 5761]
    assert q.storage_dtype.value is q.stored_shape.value is None
    assert stores[q.storage_id].capacity.status == "unknown"
    assert q.storage_dtype.reason == q.stored_shape.reason == stores[q.storage_id].capacity.reason
    assert "未独立写出" in q.storage_dtype.reason
    assert pv.shape.value == [1, 1, 96, 512] and pv.stored_shape.value == [1, 96, 512]
    assert pv.storage_dtype.value == "BF16" and stores[pv.storage_id].capacity.value == 98304
    assert "独立 LSE 192 B" in pv.evidence[0].explanation
    for t in (q, pv):
        assert t.compute_dtype.value is t.accumulation_dtype.value is None
    with pytest.raises(ValueError):
        product.apply_mla_attention(*graph)


@pytest.mark.parametrize(
    "fault",
    [
        "edge",
        "topology",
        "page",
        "history",
        "lse",
        "precision",
        "alias",
        "prior",
        "proof",
        "input",
        "format",
        "scratch",
    ],
)
def test_invalid_conditions_leave_ir_unchanged(graph, fault):
    ir, analysis, phase, proof, history = graph
    ts = {t.id: t for t in ir.tensors}
    ms = {(m.node_id, m.name): m.metric for m in analysis.metrics}
    if fault == "edge":
        ts[P + "latent_values.out"].consumers = []
    elif fault == "topology":
        next(n for n in ir.nodes if n.id == P + "query_format").operator = "cast"
    elif fault == "page":
        ms[P + "cache_read", "logical_read"].known_subtotal -= 4
    elif fault == "history":
        history -= 1
    elif fault == "lse":
        ms[P + "v_expand", "logical_read"].value += 192
    elif fault == "precision":
        ts[P + "pv.out"].accumulation_dtype.value = "FP32"
    elif fault == "alias":
        ts[P + "v_expand.out"].storage_id = P + "pv.out.storage"
    elif fault == "prior":
        ir.storages[-1].capacity.status = "known"
    elif fault == "proof":
        proof.reference = "unverified"
    elif fault == "input":
        ts[P + "q_shared.out"].storage_dtype.value = "FP16"
    elif fault == "format":
        ts[P + "q_absorb.out"].stored_shape.value = [512, 96]
    else:
        ms[P + "pv", "logical_write"].value += 196992
    before = deepcopy(ir)
    with pytest.raises(ValueError):
        product.apply_mla_attention(ir, analysis, phase, proof, history)
    assert before == ir


def test_source_digest_required(tmp_path):
    p = load_runtime_baseline(Path("evals/m2/kimi3_runtime_mla_attention_fused.json"))
    path = tmp_path / "runtimes/vllm" / product.RUNTIME_COMMIT / product.DECODE
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong kernel")
    with pytest.raises(ValueError):
        product.mla_attention_evidence(tmp_path, p.activation)
