"""Explicit v14 conditions, temporal reuse, and atomic replacement of activation aliases."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import expert_workspace as product
from model2hardware.runtime_profile import ExpertWorkspaceProfile, load_runtime_baseline
from tests.test_f09_expert_workspace import BASE, PHASE, fixture


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_profile(mode):
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_workspace_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_kda_projection_{mode}.json"))
    assert isinstance(p.activation, ExpertWorkspaceProfile)
    assert not isinstance(old.activation, ExpertWorkspaceProfile)
    assert p.activation.plan.endswith(f"expert_workspace_{mode}_v14")
    proof = product.expert_workspace_evidence(Path("sources"), p.activation)
    assert old.sha256 in proof.assumptions[0]
    for key in ("expert_workspace_case", "kda_projection_case", "activation_case"):
        with pytest.raises(ValueError):
            replace(p, settings=tuple(s for s in p.settings if s[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(p, sha256=old.sha256).validate()


def graph():
    ir = Obj(tensors=[], storages=[], nodes=[])
    analysis = Obj(metrics=[])
    for index in range(1, 93):

        def layer(key: str, idx: int = index) -> str:
            return key.replace(".092.", f".{idx:03d}.")

        ts, stores, _, inputs, metrics, nodes = fixture()
        inputs[BASE + "combine"] = {BASE + "weighted.out", PHASE + ".layer.092.ffn.router.topk.out"}
        for user, keys in inputs.items():
            for key in keys:
                users = ts.setdefault(key, {}).setdefault("consumers", [])
                if user not in users:
                    users.append(user)
        for key, t in ts.items():
            t["id"] = layer(key)
            t["consumers"] = [layer(u) for u in t.get("consumers", [])]
            t["storage_id"] = layer(t.get("storage_id", key + ".storage"))
            if "producer" in t:
                t["producer"] = layer(t["producer"])
            ir.tensors.append(
                Obj(
                    evidence=["old", "F08"],
                    **{k: Obj(**v) if isinstance(v, dict) else v for k, v in t.items()},
                )
            )
        ir.nodes.extend(Obj(id=layer(k), operator=v) for k, v in nodes.items())
        ir.storages.extend(
            Obj(id=layer(k), category=v["category"], capacity=Obj(**v["capacity"]))
            for k, v in stores.items()
        )
        analysis.metrics.extend(
            Obj(node_id=layer(k), name=n, metric=Obj(**v)) for (k, n), v in metrics.items()
        )
    return ir, analysis, Obj(reference=product.EXPERT_WORKSPACE_SPEC, status="conditional")


def test_live_views_only():
    ir, analysis, proof = graph()
    product.apply_expert_workspace(ir, analysis, PHASE, proof)
    ts = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    assert len(stores) == 92 * 5
    for i in range(1, 93):
        base = BASE.replace(".092.", f".{i:03d}.")
        sid = base + "gate_up_proj.out.storage"
        assert stores[sid].capacity.value == 196608
        for role, offset in [("gate", 0), ("up", 6144)]:
            t = ts[base + role + "_proj.out"]
            assert t.storage_id == sid and t.id + ".storage" not in stores
            assert t.storage_dtype.value == "BF16" and t.stored_shape.value == [16, 3072]
            assert t.evidence[1] == "F08"
            assert f"偏移 {offset} B" in t.evidence[0].explanation
        for name in ("down_proj", "weighted", "situ.cast_back", "combine"):
            t = ts[base + name + ".out"]
            assert t.storage_id == t.id + ".storage" and t.storage_dtype.value is None


@pytest.mark.parametrize(
    "fault",
    [
        "proof",
        "collision",
        "alias",
        "control",
        "charge",
        "down",
        "weight",
        "precision",
        "early",
        "size",
        "macs",
        "shape",
    ],
)
def test_fails_before_edit(fault, monkeypatch):
    ir, analysis, proof = graph()
    ts = {t.id: t for t in ir.tensors}
    metrics = {(m.node_id, m.name): m.metric for m in analysis.metrics}
    if fault == "proof":
        proof.status = "unknown"
    elif fault == "collision":
        ir.storages.append(Obj(id=BASE + "gate_up_proj.out.storage"))
    elif fault == "alias":
        ts[BASE + "weighted.out"].storage_id = BASE + "up_proj.out.storage"
    elif fault == "control":
        ts[PHASE + ".layer.092.ffn.router.topk.out"].consumers.remove(BASE + "combine")
    elif fault == "charge":
        metrics[BASE + "up_proj", "logical_write"].known_subtotal = 98304
    elif fault == "down":
        ts[BASE + "down_proj.out"].storage_dtype.value = "BF16"
    elif fault == "weight":
        ts[BASE + "gate_bank"].storage_id = BASE + "w2_weight.storage"
    elif fault == "precision":
        ts[BASE + "up_proj.out"].accumulation_dtype.value = None
    elif fault == "early":
        windows = product.flow(True)["workspace_uses"]
        windows[-1] = ("weighted_down", "workspace2", 1, 4)
        monkeypatch.setattr(product, "flow", lambda _: dict(workspace_uses=windows))
    elif fault == "size":
        monkeypatch.setattr(product, "workspace", lambda *args: dict(workspace13_bytes=98304))
    elif fault == "macs":
        metrics[BASE + "gate_proj", "macs"].value = 0
    else:
        ts[BASE + "combine.out"].shape.value = [1, 1, 3072]
    with pytest.raises(ValueError):
        product.apply_expert_workspace(ir, analysis, PHASE, proof)
    assert ts[BASE.replace(".092.", ".001.") + "gate_proj.out"].storage_dtype.value is None
    assert ir.storages[0].capacity.status == "unknown"
