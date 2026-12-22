"""F03-C3: shared cold storage, projection boundaries and fail-closed cases."""

from dataclasses import replace

import pytest
from test_f03_configuration import make_mla_graph
from test_kimi3 import tiny_sources as _tiny

from model2hardware.mla_cache import MLACachePlan
from model2hardware.mla_conditions import verify_mla_layers
from model2hardware.mla_projection import FORMULA, apply_mla_projections, check_views, cold_views
from model2hardware.resource_analysis import Access, AccessPlan, resource_analysis
from model2hardware.runtime_layout import RuntimePlan
from model2hardware.runtime_profile import CONV_PROFILE, MLA_PROFILE, load_runtime_baseline

tiny_sources = _tiny


def test_asymmetric_split_covers_every_element_once():
    uk, uv = cold_views(3, 4, 2, 5)
    assert uk.shape == (3, 2, 4)
    assert uv.shape == (3, 4, 5)
    assert uk.stride == (28, 4, 1) and uv.stride == (28, 1, 4)
    addresses = []
    for h in range(3):
        for view in (uk, uv):
            for i in range(view.shape[1]):
                for j in range(view.shape[2]):
                    addresses.append(
                        view.offset + h * view.stride[0] + i * view.stride[1] + j * view.stride[2]
                    )
    assert sorted(addresses) == list(range(84))


@pytest.mark.parametrize(
    "field,value",
    [
        ("offset", 0),
        ("offset", 65535),
        ("offset", 65537),
        ("stride", (131071, 1, 512)),
        ("stride", (131072, 512, 1)),
        ("shape", (96, 128, 512)),
    ],
)
def test_bad_uv_rejected(field, value):
    uk, uv = cold_views(96, 512, 128, 128)
    check_views(uk, uv)
    with pytest.raises(ValueError):
        check_views(uk, replace(uv, **{field: value}))


@pytest.fixture
def projections(tiny_sources):
    ir, case, config, kinds, checkpoint, specs = make_mla_graph(tiny_sources)
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "ignore": ["re:.*self_attn.*"],
    }
    rows = verify_mla_layers(ir, case, config, kinds, checkpoint)
    plan = MLACachePlan(
        tuple(row["node_id"] for row in rows),
        case.history_tokens,
        load_runtime_baseline(MLA_PROFILE),
    )
    runtime = RuntimePlan(
        {
            a + "." + s: AccessPlan("load", "fixture", (), ())
            for a in plan.roots
            for s in ("w_uk", "w_uv")
        },
        {},
        {},
    )
    return ir, config, checkpoint, specs, plan, runtime


def test_shared_bank_and_bmm(projections):
    ir, _, _, specs, plan, runtime = projections
    notes = apply_mla_projections(*projections)
    assert len(notes) == 24
    report = resource_analysis(
        ir, specs, runtime.access_plans, resident_scope_notes=notes, mla_cache=plan
    )
    rows = {(r.node_id, r.name): r.metric for r in report.metrics}
    tensors = {t.id: t for t in ir.tensors}
    for root in plan.roots:
        bank = root + ".kv_b_weight"
        assert tensors[bank].stored_shape.value == [24576, 512]
        for s, shape in (("w_uk", [96, 128, 512]), ("w_uv", [96, 512, 128])):
            t = tensors[root + "." + s + ".out"]
            assert t.storage_id == tensors[bank].storage_id
            assert t.stored_shape.value == shape and t.storage_dtype.value == "BF16"
            assert rows[root + "." + s, "logical_read"].value == 0
            assert rows[root + "." + s, "logical_write"].value == 0
        for op, read, write in (("q_absorb", 12607488, 98304), ("v_expand", 12681216, 24576)):
            key = root + "." + op
            assert rows[key, "logical_read"].value == read
            assert rows[key, "logical_write"].value == write
            assert rows[key, "logical_read"].formula_ref == FORMULA
            assert rows[key, "resident_capacity"].value == 25165824
        assert rows[root, "resident_capacity"].known_subtotal == 25165824 + 6 * 1152
    assert rows[ir.nodes[0].id, "resident_capacity"].known_subtotal == 603979776 + 24 * 6 * 1152


@pytest.mark.parametrize(
    "change",
    [
        "profile",
        "ignore",
        "quant",
        "header",
        "size",
        "dtype",
        "alias",
        "extra",
        "loader",
        "access",
        "contraction",
        "swap",
        "activation",
        "consumer",
    ],
)
def test_bad_last_layer_no_partial_commit(projections, change):
    ir, config, checkpoint, specs, plan, runtime = projections
    p = plan.roots[-1] + "."
    tensors = {t.id: t for t in ir.tensors}
    entry = "language_model.model.layers.92.self_attn.kv_b_proj.weight"
    q = p + "q_absorb"
    if change == "profile":
        plan = replace(plan, profile=load_runtime_baseline(CONV_PROFILE))
    elif change == "ignore":
        config["quantization_config"]["ignore"] = []
    elif change == "quant":
        config["quantization_config"]["format"] = "other"
    elif change == "header":
        checkpoint.entries[entry] = replace(checkpoint.entries[entry], shape=(512, 24576))
    elif change == "size":
        checkpoint.entries[entry] = replace(checkpoint.entries[entry], end=2)
    elif change == "dtype":
        checkpoint.entries[entry] = replace(checkpoint.entries[entry], dtype="F16")
    elif change == "alias":
        tensors[p + "w_uv.out"].storage_id = tensors[plan.roots[0] + ".kv_b_weight"].storage_id
    elif change == "extra":
        runtime.resident_extras[q] = {p + "kv_b_weight.storage"}
    elif change == "loader":
        runtime.access_plans[p + "w_uv"] = AccessPlan(
            "bad", "fixture", (Access(p + "kv_b_weight", 1),), ()
        )
    elif change == "access":
        runtime.access_plans[q] = AccessPlan("bad", "fixture", (), ())
    elif change == "contraction":
        specs[q] = replace(specs[q], contraction="incorrect")
    elif change == "swap":
        specs[q] = replace(specs[q], inputs=specs[q].inputs[::-1])
    elif change == "activation":
        tensors[p + "pv.out"].storage_dtype.value = "FP32"
    elif change == "consumer":
        tensors[p + "w_uv.out"].consumers.append(q)
    with pytest.raises(ValueError):
        apply_mla_projections(ir, config, checkpoint, specs, plan, runtime)
    assert plan.roots[0] + ".q_absorb" not in runtime.access_plans
    assert tensors[plan.roots[0] + ".kv_b_weight"].storage_dtype.value is None
