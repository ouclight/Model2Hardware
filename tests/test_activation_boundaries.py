"""F07-I02 credit protection, true K3 graph crossings and negative controls."""

from pathlib import Path

import pytest

from model2hardware import activation_boundaries as ab
from model2hardware.kimi3 import build_kimi3_decode
from model2hardware.resource_analysis import metric
from model2hardware.runtime_profile import HYBRID_PROFILE, load_runtime_baseline
from model2hardware.scenarios import make_kimi3_decode_scenario
from model2hardware.snapshots import load_kimi3_sources

PROFILE = Path("evals/m2/kimi3_runtime_activation_fused.json")


def unknown():
    return metric(None, "B", "F-C-TRAFFIC-1", "test")


@pytest.mark.parametrize("amount", [-1, True, 0.5, None])
def test_invalid_increment(amount):
    with pytest.raises(ValueError):
        ab.augment(unknown(), None, amount, "event", "读")


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("value", 0),
        ("known_subtotal", 0),
        ("status", "known"),
        ("unit", "MAC"),
        ("formula_ref", "unverified"),
    ],
)
def test_invalid_write_does_not_partially_update_read(field, bad):
    values = dict(logical_read=unknown(), logical_write=unknown())
    setattr(values["logical_write"], field, bad)
    with pytest.raises(ValueError):
        ab.apply_event(values, ab.Event("event", 1, 2))
    assert values["logical_read"] == unknown()


def test_idempotence_guard_and_zero_direction():
    read = unknown()
    values = dict(logical_read=read, logical_write=unknown())
    event = ab.Event("test", 0, 14336)
    ab.apply_event(values, event)
    assert values["logical_read"] is read
    with pytest.raises(ValueError):
        ab.apply_event(values, event)
    assert values["logical_write"].known_subtotal == 14336


@pytest.fixture(scope="module")
def built():
    scenario = make_kimi3_decode_scenario(
        sources_root=Path("sources"), target_tokens_per_second=20, runtime_profile_path=PROFILE
    )
    data = build_kimi3_decode(scenario, runtime_profile_path=PROFILE)
    return (
        data,
        scenario.id + ".decode",
        load_runtime_baseline(PROFILE),
        load_kimi3_sources(Path("sources")).text_config,
    )


def test_real_row_charges(built):
    data, phase, profile, config = built
    events = ab.plan_boundaries(data.ir, phase, profile, config)
    assert len(events) == 192
    assert sum(e.reads for e in events.values()) == 17162240
    assert sum(e.writes for e in events.values()) == 5593088
    assert data.analysis.formula_version == "m2-resource-17-activation-attention"
    metrics = {(r.node_id, r.name): r.metric for r in data.analysis.metrics}
    for node, read, write in [
        ("layer.000.pre_attention.cast_back", 14336, 28672),
        ("layer.012.pre_attention.cast_back", 43008, 43008),
        ("layer.012.pre_ffn.cast_back", 43008, 14336),
        ("final_attnres.cast_back", 143360, 28672),
        ("embedding.lookup", 14336, 14336),
        ("layer.000.ffn.gate_proj", 484456448, 135168),
        ("layer.000.ffn.situ.cast_back", 135168, 67584),
        ("layer.000.ffn.down_proj", 484509696, 14336),
        ("output.final_norm.square", 28672, 14336),
    ]:
        for direction, expected in [("logical_read", read), ("logical_write", write)]:
            m = metrics[phase + "." + node, direction]
            assert m.status == "incomplete" and m.value is None and m.known_subtotal == expected
    assert metrics[phase + ".embedding.lookup", "logical_read"].formula_ref == ab.WEIGHT_RULE
    assert metrics[phase + ".layer.000.ffn.up_proj", "logical_read"].known_subtotal == 484442112
    assert metrics[phase + ".layer.000.ffn.up_proj", "logical_write"].status == "unknown"
    for root in [data.scenario.id, phase]:
        assert metrics[root, "logical_read"].known_subtotal == 137650994132
        assert metrics[root, "logical_write"].known_subtotal == 532963332
        assert metrics[root, "resident_capacity"].known_subtotal == 1560602590336


@pytest.mark.parametrize(
    "fault",
    ["old", "block", "alias", "wrong_delta", "reset", "final", "consumer", "width", "operator"],
)
def test_invalid_crossings(built, monkeypatch, fault):
    data, phase, profile, config = built
    outputs = {t.producer.removeprefix(phase + "."): t for t in data.ir.tensors if t.producer}
    if fault == "old":
        profile = load_runtime_baseline(HYBRID_PROFILE)
    elif fault == "block":
        config = dict(config, attn_res_block_size=13)
    elif fault == "alias":
        monkeypatch.setattr(
            outputs["layer.000.ffn.up_proj"],
            "storage_id",
            outputs["layer.000.ffn.gate_proj"].storage_id,
        )
    elif fault == "width":
        monkeypatch.setattr(outputs["layer.000.ffn.situ.cast_back"].shape, "value", [1, 1, 1])
    elif fault == "operator":
        node = next(n for n in data.ir.nodes if n.id == phase + ".layer.000.ffn.gate_proj")
        monkeypatch.setattr(node, "operator", "cast")
    else:
        name = {
            "wrong_delta": "layer.011.ffn.merge",
            "reset": "layer.012.attention.o_proj",
            "final": "final_attnres.cast_back",
            "consumer": "layer.003.pre_attention.cast_back",
        }[fault]
        monkeypatch.setattr(outputs[name], "consumers", [phase + ".layer.001.residual.add"])
    with pytest.raises(ValueError):
        ab.plan_boundaries(data.ir, phase, profile, config)


def test_moe_credits_and_tail(built):
    from model2hardware.moe_boundaries import plan_moe

    data, phase, profile, config = built
    plan, members = plan_moe(data.ir, phase, profile, config)
    assert len(members) == 5428 and len(plan) == 1104
    assert sum(x.reads for x in plan.values()) == 49647616
    assert sum(x.writes for x in plan.values()) == 47339520
    metrics = {(r.node_id, r.name): r.metric for r in data.analysis.metrics}
    for i in range(1, 93):
        p = phase + f".layer.{i:03d}.ffn."
        for name, read, write in [
            ("router.projection", 12845056 + 14336, 3584),
            ("routed_down_proj", 51380224 + 14336, 7168),
            ("selected_experts.gate_proj", 7168, 196608),
            ("selected_experts.situ.cast_back", 196608, 98304),
            ("selected_experts.down_proj", 98304, 114688),
            ("selected_experts.combine", 114688, 7168),
            ("routed_norm.affine", 14336, 7168),
            ("routed_up_proj", 51380224 + 7168, 14336),
            ("shared.gate_proj", 88080384 + 14336, 24576),
            ("shared.situ.cast_back", 24576, 12288),
            ("shared.down_proj", 88080384 + 12288, 14336),
            ("merge", 28672, 14336),
        ]:
            for key, value in (("logical_read", read), ("logical_write", write)):
                m = metrics[p + name, key]
                assert m.value is None and m.status == "incomplete" and m.known_subtotal == value
                assert m.formula_ref == ab.FORMULA
        assert metrics[p + "router.sigmoid", "logical_read"].value == 3584
        assert metrics[p + "router.runtime_routing", "logical_write"].value == 64
        assert metrics[p + "shared.up_proj", "logical_read"].known_subtotal == 88080384
        assert metrics[p + "shared.up_proj", "logical_write"].status == "unknown"
        assert metrics[p + "selected_experts.weighted", "logical_write"].status == "unknown"
        assert metrics[p + "selected_experts.up_proj", "logical_read"].status == "unknown"
        assert (
            metrics[p + "selected_experts.gate_gather", "logical_read"].known_subtotal == 93585408
        )


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "count",
        "shared",
        "format",
        "weight_view",
        "control",
        "merge",
        "target",
        "alias",
        "tail",
        "shape",
    ],
)
def test_invalid_moe_crossings(built, monkeypatch, fault):
    from model2hardware.moe_boundaries import plan_moe

    data, phase, profile, config = built
    p = phase + ".layer.092.ffn."
    out = {t.producer: t for t in data.ir.tensors}
    combine = out[p + "selected_experts.combine"]
    if fault == "profile":
        profile = load_runtime_baseline(HYBRID_PROFILE)
    elif fault == "count":
        config = dict(config, num_experts_per_token=8)
    elif fault == "alias":
        monkeypatch.setattr(combine, "storage_id", out[p + "routed_down_proj"].storage_id)
    elif fault == "weight_view":
        monkeypatch.setattr(out[p + "selected_experts.weight_view"], "storage_id", "new")
    elif fault == "shape":
        monkeypatch.setattr(combine.shape, "value", [1, 1, 7168])
    else:
        name = {
            "shared": "shared.gate_proj",
            "format": "selected_experts.up_format",
            "control": "router.topk",
            "merge": "shared.down_proj",
            "target": "selected_experts.combine",
            "tail": "merge",
        }[fault]
        monkeypatch.setattr(out[p + name], "consumers", [])
    with pytest.raises(ValueError):
        plan_moe(data.ir, phase, profile, config)


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_attention_charges(built, mode):
    from model2hardware.attention_boundaries import plan_attention

    data, phase, _, config = built
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_activation_{mode}.json"))
    events = plan_attention(data.ir, phase, profile, config)
    extra = 24 if mode == "materialized" else 0
    assert len(events) == 582 + extra
    assert sum(e.reads for e in events.values()) == 8736960 + extra * 24576
    assert sum(e.writes for e in events.values()) == 15498432 + extra * 24576
    metrics = {(r.node_id, r.name): r.metric for r in data.analysis.metrics}
    for i in range(93):
        p = f"{phase}.layer.{i:03d}.attention."
        if i % 4 == 3 or i == 92:
            assert (p + "output_sigmoid" in events) == bool(extra)
            assert metrics[p + "output_sigmoid", "logical_read"].status == "unknown"
            assert events[p + "g_proj"].reads == events[p + "q_a_proj"].reads == 14336
            assert metrics[p + "pv", "logical_write"].value == 98496
        else:
            for name, r, w in [
                ("cast_back", 24576, 49152),
                ("gate_bias", 73728, 0),
                ("beta_sigmoid", 192, 0),
            ]:
                k = p + "recurrence." + name
                read = metrics[k, "logical_read"]
                write = metrics[k, "logical_write"]
                assert read.known_subtotal == r and read.value is None
                if w:
                    assert write.known_subtotal == w and write.value is None
                    assert "runtime.copy_to_core" in read.reason
                    assert "融合边界" in read.evidence.assumptions[-2]
                else:
                    assert write.value == 0 and write.status == "known"


@pytest.mark.parametrize(
    "fault", ["alias", "input", "gate", "copy", "shape", "sink", "nope", "profile"]
)
def test_bad_attention_crossings(built, monkeypatch, fault):
    from model2hardware.attention_boundaries import plan_attention

    data, phase, profile, config = built
    out = {t.producer: t for t in data.ir.tensors}
    k = phase + ".layer.000.attention."
    m = phase + ".layer.092.attention."
    if fault == "profile":
        profile = load_runtime_baseline(HYBRID_PROFILE)
    elif fault == "nope":
        config = dict(config, mla_use_nope=False)
    elif fault == "alias":
        monkeypatch.setattr(out[k + "recurrence.beta_heads"], "storage_id", "wrong")
    elif fault == "shape":
        monkeypatch.setattr(out[m + "q_a_proj"].shape, "value", [1, 1, 2112])
    else:
        key = {
            "input": phase + ".layer.092.pre_attention.cast_back",
            "gate": m + "g_proj",
            "copy": k + "recurrence.readout",
            "sink": k + "o_proj",
        }[fault]
        monkeypatch.setattr(out[key], "consumers", [])
    with pytest.raises(ValueError):
        plan_attention(data.ir, phase, profile, config)
