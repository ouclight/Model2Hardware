"""F08-I04 only the audited fused path counts comparisons."""

from dataclasses import replace
from pathlib import Path

import pytest
from test_kimi3 import tiny_sources as _tiny
from test_routing_access import routers as _routers

from model2hardware.contracts import KnownText
from model2hardware.resource_analysis import resource_analysis
from model2hardware.resource_rules import operator_counts
from model2hardware.routing_access import apply_routing
from model2hardware.runtime_profile import load_runtime_baseline

tiny_sources = _tiny
routers = _routers


def profile(mode="counts_fused"):
    return load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_{mode}.json"))


@pytest.mark.parametrize("mode", ["counts_fused", "counts_materialized", "activation_fused"])
def test_selected_comparisons(routers, mode):
    g, ir, phase, cfg, ck, _ = routers
    plans = {}
    apply_routing(ir, phase, cfg, ck, profile(mode), g.operation_specs, plans)
    result = resource_analysis(ir, g.operation_specs, plans)
    metrics = {(r.node_id, r.name): r.metric for r in result.metrics}
    selected = mode.startswith("counts")
    assert sum(s.fused_topk for s in g.operation_specs.values()) == (92 if selected else 0)
    for i in range(1, 93):
        root = f"{phase}.layer.{i:03d}.ffn.router"
        k = root + ".topk"
        special = metrics[k, "special_operations"]
        assert special.value == (5584 if selected else None)
        assert special.formula_ref.endswith("COMPARE-2" if selected else "COMPARE-1")
        assert metrics[k, "macs"].value == metrics[k, "flops"].value == 0
        assert metrics[k, "logical_read"].value == 0
        assert metrics[k, "logical_write"].value == 64
        assert metrics[root, "special_operations"].status == "unknown"


@pytest.mark.parametrize("fault", ["score", "output", "extra", "flags", "group", "fallback"])
def test_refuse_before_binding(routers, fault):
    g, ir, phase, cfg, ck, _ = routers
    p = phase + ".layer.092.ffn.router."
    key = p + "topk"
    if fault == "score":
        g.tensors[p + "corrected.out"].compute_dtype = KnownText(value="BF16", reason=None)
    elif fault == "output":
        g.tensors[key + ".out"].compute_dtype = KnownText(value="INT64", reason=None)
    elif fault == "extra":
        next(
            n for n in ir.nodes if n.id.endswith("selected_experts.combine")
        ).operator = "topk_indices"
    elif fault == "flags":
        g.operation_specs[key] = replace(g.operation_specs[key], integer=True)
    elif fault == "group":
        cfg["num_expert_group"] = 2
    else:
        cfg["use_grouped_topk"] = False
    plans = {}
    with pytest.raises(ValueError):
        apply_routing(ir, phase, cfg, ck, profile(), g.operation_specs, plans)
    assert not plans and not any(s.fused_topk for s in g.operation_specs.values())


@pytest.mark.parametrize("fault", ["ids", "k", "experts", "batch"])
def test_fixed_shape_and_ids(routers, fault):
    g, ir, phase, cfg, ck, _ = routers
    apply_routing(ir, phase, cfg, ck, profile(), g.operation_specs, {})
    key = phase + ".layer.001.ffn.router.topk"
    spec = g.operation_specs[key]
    out = g.tensors[spec.output]
    scores = g.tensors[spec.inputs[0]]
    if fault == "ids":
        out.storage_dtype = KnownText(value="INT64", reason=None)
    elif fault == "k":
        out.shape.value = [1, 1, 8]
    elif fault == "experts":
        scores.shape.value = [1, 1, 1024]
    else:
        scores.shape.value = [2, 1, 896]
        out.shape.value = [2, 1, 16]
    with pytest.raises(ValueError, match="single-row"):
        operator_counts(next(n for n in ir.nodes if n.id == key), spec, g.tensors)
