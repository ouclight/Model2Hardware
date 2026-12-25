import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import expert_down_storage as product
from model2hardware.runtime_profile import ExpertDownProfile, load_runtime_baseline
from tests.test_f09_expert_down import IDS, PHASE, C, D, V, W, make_graph


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_expert_down_profile(mode):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_down_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_kda_recurrence_{mode}.json"))
    assert isinstance(profile.activation, ExpertDownProfile)
    assert not isinstance(old.activation, ExpertDownProfile)
    evidence = product.expert_down_evidence(Path("sources"), profile.activation)
    assert old.sha256 in evidence.assumptions[0]
    for key in (
        "expert_down_case",
        "kda_recurrence_case",
        "activation_access_case",
        "expert_workspace_case",
    ):
        with pytest.raises(ValueError):
            replace(profile, settings=tuple(s for s in profile.settings if s[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(profile, sha256=old.sha256).validate()


@pytest.fixture
def product_graph(monkeypatch):
    monkeypatch.setattr(product, "LAYERS", (1,))
    ts, stores, aliases, inputs, metrics, nodes = make_graph()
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
    proof = product.Evidence(
        status="conditional", reference=product.EXPERT_DOWN_SPEC, explanation="test", assumptions=[]
    )
    return ir, analysis, PHASE, proof


def test_weighted_view_and_target(product_graph):
    ir, analysis, *_ = product_graph
    ts = {t.id: t for t in ir.tensors}
    before = deepcopy(analysis)
    refs = [(t.id, t.storage_id) for t in ir.tensors]
    stores = {s.id: s for s in ir.storages}
    product.apply_expert_down(*product_graph)
    assert analysis == before and refs == [(t.id, t.storage_id) for t in ir.tensors]
    assert list(stores) == [s.id for s in ir.storages]
    down, w, c = [ts[key + ".out"] for key in (D, W, C)]
    assert down.storage_dtype.value is down.stored_shape.value is None
    assert "未独立写出" in down.storage_dtype.reason
    assert stores[down.storage_id].capacity.status == "unknown"
    assert w.compute_dtype.value == w.storage_dtype.value == c.storage_dtype.value == "BF16"
    assert w.accumulation_dtype.value is c.compute_dtype.value is None
    assert c.accumulation_dtype.value == "FP32"
    for t, n in [(w, 16), (c, 1)]:
        cap = stores[t.storage_id].capacity
        assert cap.status == "known" and cap.value == n * 3584 * 2
        assert t.stored_shape.value == [n, 3584] and cap.evidence == t.evidence[0]
    with pytest.raises(ValueError):
        product.apply_expert_down(*product_graph)


@pytest.mark.parametrize(
    "change",
    [
        "alias",
        "control",
        "copy",
        "dtype",
        "routing",
        "scope",
        "charge",
        "flops",
        "consumer",
        "capacity",
    ],
)
def test_incompatible_boundary(product_graph, change):
    ir, analysis, _, proof = product_graph
    ts = {t.id: t for t in ir.tensors}
    metrics = {(m.node_id, m.name): m.metric for m in analysis.metrics}
    if change == "alias":
        ts[W + ".out"].storage_id = ts[D + ".out"].storage_id
    if change == "control":
        ts[IDS].consumers.remove(C)
    if change == "copy":
        metrics[C, "logical_write"].known_subtotal = 14336
    if change == "dtype":
        ts[C + ".out"].accumulation_dtype.value = "BF16"
    if change == "routing":
        ts[V].storage_dtype.value = "BF16"
    if change == "scope":
        proof.reference = "other"
    if change == "charge":
        metrics[W, "logical_write"].known_subtotal = 114688
    if change == "flops":
        metrics[W, "flops"].value = 0
    if change == "consumer":
        ts[D + ".out"].consumers.append(C)
    if change == "capacity":
        ir.storages[-1].capacity.status = "known"
    before = deepcopy(ir)
    with pytest.raises(ValueError):
        product.apply_expert_down(*product_graph)
    assert ir == before
