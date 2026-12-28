import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import mla_bmm_storage as product
from model2hardware.runtime_profile import MLABMMProfile, load_runtime_baseline
from tests.test_f09_mla_bmm import PHASE, P, fixture


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_mla_profile(mode):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_bmm_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_linear_{mode}.json"))
    assert isinstance(profile.activation, MLABMMProfile)
    assert not isinstance(old.activation, MLABMMProfile)
    evidence = product.mla_bmm_evidence(Path("sources"), profile.activation)
    assert old.sha256 in evidence.assumptions[0]
    for key in (
        "mla_bmm_case",
        "mla_linear_case",
        "activation_access_case",
        "mla_sigmoid_case",
    ):
        with pytest.raises(ValueError):
            replace(profile, settings=tuple(s for s in profile.settings if s[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(profile, sha256=old.sha256).validate()


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(product, "LAYERS", (92,))
    ts, stores, _, inputs, metrics, nodes = fixture()
    for user, keys in inputs.items():
        for key in keys:
            consumers = ts.setdefault(key, {}).setdefault("consumers", [])
            if user not in consumers:
                consumers.append(user)
    for key, t in ts.items():
        t.setdefault("storage_id", key + ".storage")
        t.setdefault("evidence", [])

    def obj(d):
        return json.loads(json.dumps(d), object_hook=lambda x: Obj(**x))

    ir = Obj(
        tensors=[obj(dict(id=k, **v)) for k, v in ts.items()],
        storages=[obj(dict(id=k, **v)) for k, v in stores.items()],
        nodes=[Obj(id=k, operator=v) for k, v in nodes.items()],
    )
    analysis = Obj(metrics=[Obj(node_id=k, name=f, metric=obj(m)) for (k, f), m in metrics.items()])
    name = "language_model.model.layers.92.self_attn.kv_b_proj.weight"
    w = Obj(name=name, header="header", dtype="BF16", shape=(24576, 512), nbytes=25165824)
    cp = Obj(entries={name: w}, files={"header"})
    return ir, analysis, PHASE, product.note("test"), cp


def test_output_only(graph):
    ir, analysis, *_ = graph
    original = deepcopy(analysis)
    ts = {t.id: t for t in ir.tensors}
    pv = deepcopy(ts[P + "pv.out"])
    product.apply_mla_bmm(*graph)
    assert analysis == original and ts[P + "pv.out"] == pv
    assert [s.capacity.value for s in ir.storages if s.category == "activation"] == [98304, 24576]
    for role, shape in [("q_absorb", [96, 512]), ("v_expand", [96, 128]), ("flatten", [1, 12288])]:
        t = ts[P + role + ".out"]
        assert t.storage_dtype.value == "BF16" and t.stored_shape.value == shape
        assert t.compute_dtype.value is t.accumulation_dtype.value is None
    assert ts[P + "flatten.out"].storage_id == ts[P + "v_expand.out"].storage_id
    assert "不读 LSE" in ts[P + "v_expand.out"].evidence[0].explanation


@pytest.mark.parametrize(
    "fault",
    ["offset", "stride", "header", "alias", "input", "lse", "credit", "target", "view", "proof"],
)
def test_reject_before_mutation(graph, monkeypatch, fault):
    ir, analysis, _, proof, cp = graph
    ts = {t.id: t for t in ir.tensors}
    if fault in ("offset", "stride"):
        uk, uv = product.cold_views(96, 512, 128, 128)
        bad = replace(uv, offset=0) if fault == "offset" else replace(uv, stride=(131072, 512, 1))
        monkeypatch.setattr(product, "cold_views", lambda *_: (uk, bad))
    elif fault == "header":
        cp.files.clear()
    elif fault == "alias":
        ts[P + "flatten.out"].storage_id = P + "q_absorb.out.storage"
    elif fault == "input":
        ts[P + "q_nope.out"].evidence[0].explanation = "行跨度 256 B"
    elif fault in ("lse", "credit"):
        k, f = ("v_expand", "logical_read") if fault == "lse" else ("pv", "logical_write")
        m = next(m.metric for m in analysis.metrics if m.node_id == P + k and m.name == f)
        m.value += 192
    elif fault == "target":
        ir.storages[-1].capacity.status = "known"
    elif fault == "view":
        ts[P + "w_uv.out"].stored_shape.value = [96, 128, 512]
    else:
        proof.reference = "unverified"
    original = deepcopy(ir)
    with pytest.raises(ValueError):
        product.apply_mla_bmm(*graph)
    assert original == ir
