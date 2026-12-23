"""F04-I03 grouped_topk, with 92 synthetic layers and no real weights."""

from dataclasses import replace

import pytest
from test_kimi3 import tiny_sources as _tiny

from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.contracts import KnownText, Shape, WorkloadIR
from model2hardware.kimi3 import _Graph
from model2hardware.kimi3_ops import moe
from model2hardware.resource_analysis import AccessPlan, metric, resource_analysis
from model2hardware.routing_access import apply_routing
from model2hardware.routing_conditions import routing_case
from model2hardware.runtime_profile import MLA_PROFILE, SEMANTICS_PROFILE, load_runtime_baseline
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny


def config_for_case(config):
    return dict(
        config, num_hidden_layers=93, num_experts=896, num_experts_per_token=16, hidden_size=7168
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("num_expert_group", True),
        ("num_expert_group", 2),
        ("num_experts_per_token", 15),
        ("num_experts", 895),
        ("moe_renormalize", False),
        ("routed_scaling_factor", True),
        ("routed_scaling_factor", 2),
        ("moe_router_activation_func", "softmax"),
        ("use_grouped_topk", False),
        ("first_k_dense_replace", 0),
        ("topk_group", 2),
    ],
)
def test_reject_unreviewed_case(tiny_sources, key, value):
    cfg = config_for_case(tiny_sources[-1])
    cfg[key] = value
    with pytest.raises(ValueError):
        routing_case(cfg)


@pytest.fixture
def routers(tiny_sources):
    root, manifest, _, case, config = tiny_sources
    src = load_kimi3_sources(root, manifest)
    g = _Graph(src)
    cfg = config_for_case(config)
    g.node(case.id, None, "test", "scenario")
    phase = g.node(case.id + ".decode", case.id, "decode", "phase")
    entries = {}
    for i in range(1, 93):
        layer = g.node(phase + f".layer.{i:03d}", phase, "layer", "layer_group", layers=[i])
        x = g.tensor(f"x{i}", [1, 1, 7168], None, role="input")
        moe(g, layer, x, cfg, fused_router=True)
        for name, shape, dtype, size in (
            ("weight", (896, 7168), "BF16", 896 * 7168 * 2),
            ("e_score_correction_bias", (896,), "F32", 3584),
        ):
            key = f"language_model.model.layers.{i}.block_sparse_moe.gate." + name
            entries[key] = WeightEntry(key, shape, dtype, 0, size, "fixture")
        bias = g.tensors[layer + ".ffn.router.correction_bias"]
        bias.storage_dtype = KnownText(value="FP32", reason=None)
        bias.stored_shape = Shape(value=[896], reason=None)
        g.storages[bias.storage_id].capacity = metric(3584, "B", "fixture", "bias")
    ir = WorkloadIR(
        nodes=g.nodes,
        tensors=list(g.tensors.values()),
        storages=list(g.storages.values()),
        dependencies=[],
    )
    ck = Checkpoint(
        entries, {"fixture": src.snapshot.files[0]}, sum(e.nbytes for e in entries.values())
    )
    return g, ir, phase, cfg, ck, load_runtime_baseline(SEMANTICS_PROFILE)


def test_routing_access(routers):
    g, ir, phase, cfg, ck, profile = routers
    plans = {}
    apply_routing(ir, phase, cfg, ck, profile, g.operation_specs, plans)
    assert len(plans) == 92 * 9
    rows = {
        (m.node_id, m.name): m.metric
        for m in resource_analysis(ir, g.operation_specs, plans).metrics
    }
    for i in range(1, 93):
        r = phase + f".layer.{i:03d}.ffn.router."
        assert r + "projection" not in plans
        for leaf in (
            "sigmoid",
            "corrected",
            "topk",
            "gather",
            "sum",
            "epsilon",
            "renormalize",
            "scale",
            "runtime_routing",
        ):
            assert rows[r + leaf, "logical_read"].value == (
                3584 if leaf in {"sigmoid", "corrected"} else 0
            )
            assert rows[r + leaf, "logical_write"].value == (
                64 if leaf in {"topk", "runtime_routing"} else 0
            )
        assert rows[r + "topk", "special_operations"].status == "unknown"
        assert rows[r + "runtime_routing", "flops"].value == 0
        assert rows[r + "corrected", "resident_capacity"].value == 3584
        assert g.tensors[r + "topk.out"].storage_dtype.value == "INT32"
        assert g.tensors[r + "runtime_routing.out"].storage_dtype.value == "FP32"
        assert (
            g.tensors[
                r.removesuffix("router.") + "selected_experts.dispatch.out"
            ].storage_dtype.value
            is None
        )
    for name, expected in (
        ("logical_read", 659456),
        ("logical_write", 11776),
        ("resident_capacity", 329728),
    ):
        assert rows[phase, name].known_subtotal == expected
    with pytest.raises(ValueError):
        apply_routing(ir, phase, cfg, ck, profile, g.operation_specs, plans)


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "fallback",
        "repeated",
        "header",
        "bias_copy",
        "consumer",
        "reverse",
        "wrong_gather",
        "width",
        "alias",
        "boundary",
    ],
)
def test_reject_conflicts_atomically(routers, fault):
    g, ir, phase, cfg, ck, profile = routers
    r = phase + ".layer.092.ffn.router."
    plans = {}
    if fault == "profile":
        profile = load_runtime_baseline(MLA_PROFILE)
    elif fault == "fallback":
        profile = replace(
            profile, settings=tuple({**dict(profile.settings), "routing_case": "torch"}.items())
        )
    elif fault == "repeated":
        plans[r + "corrected"] = AccessPlan("existing", "fixture", (), ())
    elif fault == "header":
        name = "language_model.model.layers.92.block_sparse_moe.gate.weight"
        ck.entries[name] = replace(ck.entries[name], dtype="F32")
    elif fault == "bias_copy":
        g.storages[r + "correction_bias.storage"].capacity.value = 7168
    elif fault == "consumer":
        g.tensors[r + "sigmoid.out"].consumers.append(r + "scale")
    elif fault == "reverse":
        op = g.operation_specs[r + "renormalize"]
        g.operation_specs[r + "renormalize"] = replace(op, inputs=op.inputs[::-1])
    elif fault == "wrong_gather":
        g.tensors[r + "sigmoid.out"].consumers.remove(r + "gather")
        g.tensors[r + "corrected.out"].consumers.append(r + "gather")
    elif fault == "width":
        g.tensors[r + "topk.out"].storage_dtype = KnownText(value="INT64", reason=None)
    elif fault == "alias":
        g.tensors[r + "runtime_routing.out"].storage_id = r + "topk.out.storage"
    else:
        next(n for n in ir.nodes if n.id == r + "runtime_routing").operator = "scale"
    original = dict(plans)
    with pytest.raises(ValueError):
        apply_routing(ir, phase, cfg, ck, profile, g.operation_specs, plans)
    assert plans == original
    assert g.tensors[phase + ".layer.001.ffn.router.topk.out"].storage_dtype.value is None
