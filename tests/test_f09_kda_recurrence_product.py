import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import kda_recurrence_storage as product
from model2hardware.runtime_profile import KDARecurrenceProfile, load_runtime_baseline
from tests.test_f09_kda_recurrence import PHASE, P, fixture


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_kda_profile(mode):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_kda_recurrence_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_attention_{mode}.json"))
    assert isinstance(profile.activation, KDARecurrenceProfile)
    assert not isinstance(old.activation, KDARecurrenceProfile)
    evidence = product.kda_recurrence_evidence(Path("sources"), profile.activation)
    assert old.sha256 in evidence.assumptions[0]
    for key in (
        "kda_recurrence_case",
        "mla_attention_case",
        "activation_access_case",
        "mla_sigmoid_case",
    ):
        with pytest.raises(ValueError):
            replace(profile, settings=tuple(s for s in profile.settings if s[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(profile, sha256=old.sha256).validate()


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(product, "KDA_LAYERS", (0,))
    ts, stores, aliases, inputs, metrics, nodes = fixture()
    for sid, tids in aliases.items():
        for tid in tids:
            ts.setdefault(tid, {})["storage_id"] = sid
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
    return (
        ir,
        analysis,
        PHASE,
        product.Evidence(
            status="conditional",
            reference=product.KDA_RECURRENCE_SPEC,
            explanation="test",
            assumptions=[],
        ),
        dict(
            linear_attn_config=dict(num_heads=96, head_dim=128, gate_lower_bound=-5, kda_layers=[1])
        ),
    )


def test_explain_without_materializing(graph):
    ir, analysis, *_ = graph
    before = deepcopy(analysis)
    stores = {s.id: s for s in ir.storages}
    ts = {t.id: t for t in ir.tensors}
    product.apply_kda_recurrence(*graph)
    assert analysis == before and list(stores) == [s.id for s in ir.storages]
    for role, label in (("prediction", "更新前预测"), ("readout", "更新后读出")):
        t = ts[P + role + ".out"]
        assert t.compute_dtype.value == "FP32"
        assert t.storage_dtype.value is t.stored_shape.value is t.accumulation_dtype.value is None
        cap = stores[t.storage_id].capacity
        assert cap.status == "unknown" and label in cap.reason
        assert (
            cap.reason
            == t.evidence[0].explanation
            == t.stored_shape.reason
            == t.storage_dtype.reason
        )
        assert "tl.sum" in t.accumulation_dtype.reason


@pytest.mark.parametrize(
    "change",
    [
        "slot",
        "state",
        "copy",
        "alias",
        "precision",
        "consumer",
        "case",
        "gate",
        "layer",
        "matvec",
        "input",
    ],
)
def test_reject_drift_before_changes(graph, change):
    ir, analysis, _, proof, config = graph
    ts = {t.id: t for t in ir.tensors}
    metrics = {(m.node_id, m.name): m.metric for m in analysis.metrics}
    a = P.removesuffix("recurrence.")
    if change == "slot":
        metrics[P + "state_float", "logical_read"].value -= 4
    if change == "state":
        ts[a + "recurrent.before"].storage_dtype.value = "BF16"
    if change == "copy":
        metrics[P + "cast_back", "logical_write"].known_subtotal = 24576
    if change == "alias":
        ts[a + "flatten.out"].storage_id = "extra"
    if change == "precision":
        ts[P + "readout.out"].accumulation_dtype.value = "FP32"
    if change == "consumer":
        ts[P + "prediction.out"].consumers.append("extra")
    if change == "case":
        proof.reference = "other"
    if change == "gate":
        config["linear_attn_config"]["gate_lower_bound"] = -1
    if change == "layer":
        config["linear_attn_config"]["kda_layers"] = [2]
    if change == "matvec":
        metrics[P + "readout", "flops"].value -= 1
    if change == "input":
        ts[a + "convolution.v.out"].storage_dtype.value = "FP16"
    before = deepcopy(ir)
    with pytest.raises(ValueError):
        product.apply_kda_recurrence(*graph)
    assert before == ir
