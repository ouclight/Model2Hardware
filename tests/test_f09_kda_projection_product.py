"""KDA packed rows must be complete and fail closed before edits."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import kda_projection_storage as storage
from model2hardware.runtime_profile import KDAProjectionProfile, load_runtime_baseline


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_kda_profile(mode):
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_kda_projection_{mode}.json"))
    prior = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_ffn_{mode}.json"))
    assert isinstance(p.activation, KDAProjectionProfile)
    assert p.activation.plan.endswith(f"kda_projection_{mode}_v13")
    assert prior.sha256 in storage.kda_projection_evidence(p.activation).assumptions[0]
    for name in (
        "kda_projection_case",
        "ffn_storage_case",
        "projection_storage_case",
        "activation_case",
    ):
        with pytest.raises(ValueError):
            replace(p, settings=tuple(s for s in p.settings if s[0] != name)).validate()
    with pytest.raises(ValueError):
        replace(p, sha256=prior.sha256).validate()


def config():
    return dict(
        hidden_size=7168,
        linear_attn_config=dict(
            num_heads=96, head_dim=128, kda_layers=[i for i in range(1, 93) if i % 4]
        ),
    )


@pytest.mark.parametrize("fault", ["gap", "overlap", "order", "padding", "width", "size"])
def test_reject_bad_partition(fault, monkeypatch):
    row = storage.split_layout(96, 128)
    if fault == "gap":
        row["slices"]["f_a_proj"]["offset_bytes"] += 2
    elif fault == "overlap":
        row["slices"]["b_proj"]["offset_bytes"] -= 2
    elif fault == "padding":
        row["padding_bytes"] = 32
    elif fault == "order":
        row["slices"]["q_proj"] = row["slices"].pop("q_proj")
    elif fault == "width":
        row["slices"]["k_proj"]["size_bytes"] = 24574
    else:
        row["row_bytes"] += 32
    monkeypatch.setattr(storage, "split_layout", lambda h, d: row)
    with pytest.raises(ValueError):
        storage.projection_layout(config())


def graph():
    cfg = config()
    cp = Obj(entries={}, files={"header"})
    ts = {}
    stores = []
    nodes = []
    metrics = []
    for i in cfg["linear_attn_config"]["kda_layers"]:
        layer = f"phase.layer.{i - 1:03d}."
        base = layer + "attention."
        for role, k, n in [
            *((r, 7168, 12288) for r in "qkvg"),
            ("f_a", 7168, 128),
            ("b", 7168, 96),
            ("f_b", 128, 12288),
            ("o", 12288, 7168),
        ]:
            key = base + role + "_proj"
            name = f"language_model.model.layers.{i - 1}.self_attn.{role}_proj.weight"
            cp.entries[name] = Obj(
                name=name, header="header", shape=(n, k), nbytes=2 * k * n, dtype="BF16"
            )
            nodes.append(Obj(id=key, operator="matmul", support="represented"))
            src = {"f_b": base + "f_a_proj", "o": base + "flatten"}.get(
                role, layer + "pre_attention.cast_back"
            )
            x = ts.setdefault(
                src + ".out",
                Obj(
                    id=src + ".out",
                    storage_id=src,
                    producer=src,
                    shape=Obj(value=[1, 1, k]),
                    consumers=[],
                ),
            )
            x.consumers.append(key)
            ts[key + ".weight"] = Obj(
                id=key + ".weight",
                storage_id=key,
                role="weight",
                consumers=[key],
                shape=Obj(value=[k, n]),
                stored_shape=Obj(value=[n, k]),
                storage_dtype=Obj(value="BF16"),
            )
            sid = key + ".out.storage"
            y = Obj(
                id=key + ".out",
                storage_id=sid,
                role="intermediate",
                producer=key,
                shape=Obj(value=[1, 1, n]),
                consumers=[],
                storage_dtype=Obj(value="BF16" if role in "qkvg" else None),
                compute_dtype=Obj(value=None),
                accumulation_dtype=Obj(value=None),
                stored_shape=Obj(value=None),
                evidence=[],
            )
            ts[y.id] = y
            stores.append(Obj(id=sid, category="activation", capacity=Obj(status="unknown")))
            if role in ("g", "f_b"):
                view = base + ("gate_heads" if role == "f_b" else "output_gate_heads")
                y.consumers.append(view)
                ts[view + ".out"] = Obj(
                    id=view + ".out",
                    storage_id=sid,
                    producer=view,
                    shape=Obj(value=[1, 1, 96, 128]),
                    consumers=[],
                )
            rd = 2 * k * n + {"q": 14336, "f_b": 256, "o": 24576}.get(role, 0)
            wr = {"q": 98752, "f_b": 24576, "o": 14336}.get(role)
            for field, unit, value in [
                ("logical_read", "B", rd),
                ("logical_write", "B", wr),
                ("macs", "MAC", k * n),
                ("flops", "FLOPs", 2 * k * n),
            ]:
                m = Obj(
                    unit=unit,
                    value=None if unit == "B" else value,
                    known_subtotal=value if unit == "B" else None,
                    status="known" if unit != "B" else "unknown" if value is None else "incomplete",
                )
                metrics.append(Obj(node_id=key, name=field, metric=m))
    return (
        Obj(nodes=nodes, storages=stores, tensors=list(ts.values())),
        Obj(metrics=metrics),
        "phase",
        Obj(status="conditional", reference=storage.KDA_PROJECTION_SPEC),
        cfg,
        cp,
    )


def test_alias_and_billing():
    args = graph()
    ir, analysis = args[:2]
    before = repr(analysis)
    storage.apply_kda_projections(*args)
    assert repr(analysis) == before
    ts = {t.id: t for t in ir.tensors}
    caps = {s.id: s.capacity.value for s in ir.storages}
    assert len(caps) == 207
    for i in args[4]["linear_attn_config"]["kda_layers"]:
        base = f"phase.layer.{i - 1:03d}.attention."
        sid = base + "in_proj_qkvgfab.out.storage"
        assert caps[sid] == 98752
        assert ts[base + "output_gate_heads.out"].storage_id == sid
        assert ts[base + "gate_heads.out"].storage_id == base + "f_b_proj.out.storage"
        for role, n in [
            *((r, 12288) for r in "qkvg"),
            ("f_a", 128),
            ("b", 96),
            ("f_b", 12288),
            ("o", 7168),
        ]:
            t = ts[base + role + "_proj.out"]
            assert t.shape.value == [1, 1, n] and t.stored_shape.value == [1, n]
            assert t.storage_dtype.value == "BF16"
            assert t.compute_dtype.value is t.accumulation_dtype.value is None
            if role in ("f_b", "o"):
                assert caps[t.storage_id] == 2 * n and t.storage_id == t.id + ".storage"
            else:
                assert t.storage_id == sid and t.id + ".storage" not in caps


@pytest.mark.parametrize(
    "fault",
    ["view", "extra", "collision", "bias", "dtype", "shape", "write", "mac", "proof", "layers"],
)
def test_reject_before_assignment(fault):
    args = graph()
    ir, analysis, _, proof, cfg, cp = args
    base = "phase.layer.090.attention."
    ts = {t.id: t for t in ir.tensors}
    w = list(cp.entries.values())[-1]
    if fault == "view":
        ts[base + "output_gate_heads.out"].storage_id = "wrong"
    elif fault == "extra":
        ts[base + "flatten.out"].storage_id = base + "b_proj.out.storage"
    elif fault == "collision":
        ir.storages.append(Obj(id=base + "in_proj_qkvgfab.out.storage"))
    elif fault == "bias":
        cp.entries[w.name.removesuffix("weight") + "bias"] = Obj()
    elif fault == "dtype":
        w.dtype = "FP16"
    elif fault == "shape":
        w.shape = w.shape[::-1]
    elif fault == "write":
        next(
            r.metric
            for r in analysis.metrics
            if r.node_id == base + "b_proj" and r.name == "logical_write"
        ).known_subtotal = 192
    elif fault == "mac":
        analysis.metrics[-2].metric.value = 0
    elif fault == "layers":
        cfg["linear_attn_config"]["kda_layers"].pop()
    else:
        proof.status = "unknown"
    before = repr(ir)
    with pytest.raises(ValueError):
        storage.apply_kda_projections(*args)
    assert repr(ir) == before
