"""F04-I02. Physical aliases, exact boundary ownership and adverse cases."""

from dataclasses import replace
from pathlib import Path

import pytest
from test_kimi3 import tiny_sources as _tiny

from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.contracts import KnownText, Storage, WorkloadIR
from model2hardware.gated_norm_access import compile_gated_norm, verify_gated_norm
from model2hardware.kimi3 import _Graph
from model2hardware.kimi3_ops import kda
from model2hardware.resource_analysis import metric, resource_analysis
from model2hardware.runtime_profile import MLA_PROFILE, SEMANTICS_PROFILE, load_runtime_baseline
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny


def make_checkpoint():
    entries = {}
    for i in range(69):
        name = f"language_model.model.layers.{i}.self_attn.o_norm.weight"
        entries[name] = WeightEntry(name, (128,), "F32", 0, 512, "fixture")
    return Checkpoint(entries, {}, 69 * 512)


@pytest.mark.parametrize(
    "fault",
    ["native", "noncontiguous", "v3", "header", "missing", "shape", "bytes", "count", "duplicate"],
)
def test_selection_and_weight_guard(fault):
    ck = make_checkpoint()
    profile = load_runtime_baseline(SEMANTICS_PROFILE)
    ids = list(range(69))
    name = next(iter(ck.entries))
    w = ck.entries[name]
    if fault in {"native", "noncontiguous"}:
        profile = replace(
            profile, settings=tuple({**dict(profile.settings), "gated_norm_case": fault}.items())
        )
    elif fault == "v3":
        profile = load_runtime_baseline(MLA_PROFILE)
    elif fault == "header":
        ck.entries[name] = replace(w, dtype="BF16")
    elif fault == "missing":
        del ck.entries[name]
    elif fault == "shape":
        ck.entries[name] = replace(w, shape=(96, 128))
    elif fault == "bytes":
        ck.entries[name] = replace(w, end=256)
    elif fault == "count":
        ids.pop()
    else:
        ids[0] = 1
    with pytest.raises(ValueError):
        verify_gated_norm(Path("sources"), "phase", ids, ck, profile)


@pytest.fixture
def regions(tiny_sources):
    root, manifest, _, case, cfg = tiny_sources
    cfg["linear_attn_config"].update(num_heads=96, head_dim=128)
    g = _Graph(load_kimi3_sources(root, manifest))
    g.node(case.id, None, "test", "scenario")
    phase = g.node(case.id + ".decode", case.id, "decode", "phase")
    x = g.tensor("x", [1, 1, 8], None, role="input")
    meta = g.tensor("meta", [1], None, role="input")
    ids = list(range(69))
    plan = verify_gated_norm(
        Path("sources"), phase, ids, make_checkpoint(), load_runtime_baseline(SEMANTICS_PROFILE)
    )
    for i in ids:
        layer = g.node(phase + f".layer.{i:03d}", phase, "layer", "layer_group", layers=[i])
        kda(g, layer, x, meta, cfg, triton_norm=True)
        sid = layer + ".attention.output_norm.runtime.decode_weight"
        g.storages[sid] = Storage(
            id=sid, category="weight", capacity=metric(0, "B", "fixture", "unused copy")
        )
    ir = WorkloadIR(
        nodes=g.nodes,
        tensors=list(g.tensors.values()),
        storages=list(g.storages.values()),
        dependencies=[],
    )
    return g, ir, plan


def test_gated_norm_access_and_rollup(regions):
    g, ir, plan = regions
    metrics = compile_gated_norm(ir, plan, g.operation_specs, set())
    assert len(metrics) == 69 * 9
    for root in plan.roots:
        assert metrics[root + ".output_norm.affine"][0].status == "unknown"
        assert metrics[root + ".output_norm.affine"][0].value is None
        for key, pair in metrics.items():
            if key.startswith(root + "."):
                name = key[len(root) + 1 :]
                assert (pair[0].value, pair[1].value) == {
                    "output_norm.square": (24576, 0),
                    "output_sigmoid": (24576, 0),
                    "output_norm.affine": (None, 0),
                    "output_norm.rsqrt": (0, 384),
                    "output_gated": (0, 24576),
                }.get(name, (0, 0))
    proof_count = sum(len(n.evidence) for n in ir.nodes)
    result = resource_analysis(ir, g.operation_specs, gated_norm=plan)
    assert sum(len(n.evidence) for n in ir.nodes) == proof_count
    rows = {(m.node_id, m.name): m.metric for m in result.metrics}
    for name, expected in (("logical_read", 3391488), ("logical_write", 1722240)):
        total = rows[ir.nodes[0].id, name]
        assert (total.status, total.known_subtotal) == ("incomplete", expected)
    for root in plan.roots:
        assert rows[root + ".output_norm.epsilon", "flops"].value == 96
        assert rows[root + ".output_norm", "logical_read"].known_subtotal == 24576
        assert rows[root + ".output_norm", "logical_write"].value == 384


@pytest.mark.parametrize(
    "fault",
    ["copy", "alias", "gate", "leak", "width", "weight", "occupied", "axis", "eps", "missing"],
)
def test_conflict_before_annotations(regions, fault):
    g, ir, plan = regions
    p = plan.roots[-1] + "."
    occupied = set()
    if fault == "copy":
        g.storages[p + "output_norm.runtime.decode_weight"].capacity.value = 512
    elif fault == "alias":
        g.tensors[p + "flatten.out"].storage_id = p + "g_proj.out.storage"
    elif fault == "gate":
        g.tensors[p + "output_gate_heads.out"].storage_id = p + "recurrence.cast_back.out.storage"
    elif fault == "leak":
        g.tensors[p + "output_gated.out"].consumers.append(p + "o_proj")
    elif fault in {"width", "weight"}:
        key = "g_proj.out" if fault == "width" else "output_norm.weight"
        g.tensors[p + key].storage_dtype = KnownText(value="FP32", reason=None)
    elif fault == "occupied":
        occupied.add(p + "output_norm.rsqrt")
    elif fault == "axis":
        k = p + "output_norm.reduce"
        g.operation_specs[k] = replace(g.operation_specs[k], reduction_axes=(-2,))
    elif fault == "eps":
        next(n for n in g.nodes if n.id == p + "output_norm.epsilon").label = "eps=1e-6"
    else:
        plan = replace(plan, roots=plan.roots[:-1])
    with pytest.raises(ValueError):
        compile_gated_norm(ir, plan, g.operation_specs, occupied)
    assert g.tensors[plan.roots[0] + ".output_gated.out"].storage_dtype.value is None
