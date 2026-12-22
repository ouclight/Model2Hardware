"""F03-C2 independent boundary and ownership checks."""

from dataclasses import replace

import pytest
from test_f03_configuration import make_mla_graph
from test_kimi3 import tiny_sources as _tiny

from model2hardware.mla_cache import MLACachePlan, check_slot_address, compile_mla_cache
from model2hardware.mla_conditions import verify_mla_layers
from model2hardware.resource_analysis import Access, AccessPlan, resource_analysis
from model2hardware.runtime_profile import CONV_PROFILE, MLA_PROFILE, load_runtime_baseline

tiny_sources = _tiny


def prepare(fixture, history=5):
    ir, case, config, kinds, checkpoint, specs = make_mla_graph(fixture, history)
    rows = verify_mla_layers(ir, case, config, kinds, checkpoint)
    plan = MLACachePlan(
        tuple(row["node_id"] for row in rows), history, load_runtime_baseline(MLA_PROFILE)
    )
    return ir, plan, specs


@pytest.mark.parametrize("history", [0, 15, 16, 31, 32, 4096, 8192])
def test_cache_ownership(tiny_sources, history):
    ir, plan, specs = prepare(tiny_sources, history)
    report = resource_analysis(ir, specs, mla_cache=plan)
    metrics = {(r.node_id, r.name): r.metric for r in report.metrics}
    tensors = {t.id: t for t in ir.tensors}
    active = (history + 1) * 1152
    root = ir.nodes[0].id
    for key, expected in (
        ("resident_capacity", active),
        ("logical_read", active + 222344),
        ("logical_write", 210240),
    ):
        metric = metrics[root, key]
        assert metric.status == "incomplete" and metric.value is None
        assert metric.known_subtotal == 24 * expected
    for layer in plan.roots:
        before = tensors[layer + ".latent_kv.before"]
        after = tensors[layer + ".latent_kv_write.out"]
        assert before.storage_id == after.storage_id
        assert before.storage_dtype.value == after.storage_dtype.value == "BF16"
        assert before.stored_shape.value == [1, history, 576]
        assert after.stored_shape.value == [1, history + 1, 576]
        for name, pair in {
            "q_concat": (110592, 110592),
            "kv_concat": (1152, 0),
            "cache_append": (8, 0),
            "latent_kv_write": (0, 1152),
            "qk": (110592, 0),
            "pv": (0, 98496),
            "query_format": (0, 0),
            "cache_format": (0, 0),
            "latent_values": (0, 0),
            "score_scale": (0, 0),
            "valid_positions": (0, 0),
            **{"softmax." + x: (0, 0) for x in ("max", "shift", "exp", "sum", "divide")},
        }.items():
            assert (
                tuple(
                    metrics[layer + "." + name, m].value for m in ("logical_read", "logical_write")
                )
                == pair
            )
        cache = metrics[layer + ".cache_read", "logical_read"]
        assert (
            cache.status == "incomplete" and cache.known_subtotal == active and cache.value is None
        )
        assert metrics[layer + ".cache_read", "logical_write"].value == 0
        assert metrics[layer + ".q_absorb", "logical_read"].value is None
        assert metrics[layer + ".v_expand", "logical_read"].value is None


@pytest.mark.parametrize(
    "change",
    [
        "old_plan",
        "v2",
        "missing",
        "duplicate",
        "before",
        "dtype",
        "edge",
        "extra_v",
        "alias",
        "shape",
        "control",
        "support",
    ],
)
def test_reject_before_mutating(tiny_sources, change):
    ir, plan, _ = prepare(tiny_sources)
    prefix = plan.roots[-1] + "."
    ts = {t.id: t for t in ir.tensors}
    occupied = set()
    if change == "old_plan":
        occupied.add(prefix + "latent_values")
    elif change == "v2":
        plan = replace(plan, profile=load_runtime_baseline(CONV_PROFILE))
    elif change == "missing":
        plan = replace(plan, roots=plan.roots[:-1])
    elif change == "duplicate":
        plan = replace(plan, roots=plan.roots[:-1] + plan.roots[:1])
    elif change == "before":
        ts[prefix + "latent_kv.before"].shape.value[1] += 1
    elif change == "dtype":
        ts[prefix + "latent_kv_write.out"].storage_dtype.value = "FP32"
    elif change == "edge":
        ts[prefix + "softmax.sum.out"].consumers.clear()
    elif change == "extra_v":
        ts[prefix + "cache_read.out"].consumers.append(prefix + "pv")
    elif change == "alias":
        ts[prefix + "cache_append.out"].storage_id = prefix + "latent_kv.storage"
    elif change == "shape":
        ts[prefix + "pv.out"].shape.value[-1] = 128
    elif change == "control":
        next(t for t in ir.tensors if t.id.endswith("metadata.addressing.out")).consumers.pop()
    elif change == "support":
        next(n for n in ir.nodes if n.id == prefix + "query_format").support = "represented"
    with pytest.raises(ValueError):
        compile_mla_cache(ir, plan, occupied)
    assert ts[plan.roots[0] + ".latent_kv.before"].storage_dtype.value is None
    assert all(
        s.capacity.status == "unknown" for s in ir.storages if s.category == "persistent_state"
    )


def test_padded_noncontiguous_page_mapping():
    assert check_slot_address(0, 16, (0,), 0, 9216, 576) == 0
    assert check_slot_address(15, 16, (4, 1), 79, 10000, 600) == 49000
    assert check_slot_address(16, 16, (4, 1), 16, 10000, 600) == 10000
    assert check_slot_address(17, 16, (4, 1), 17, 10000, 600) == 10600


@pytest.mark.parametrize(
    "pages,slot",
    [((4, 1), -1), ((4,), 16), ((4, 1), 17), ((4, 1), 64), ((4, 4), 64), ((-1, 1), 16)],
)
def test_invalid_slot_or_table(pages, slot):
    with pytest.raises(ValueError):
        check_slot_address(16, 16, pages, slot, 9216, 576)


def test_wrong_slot_type_and_duplicate_resident_owner(tiny_sources):
    ir, plan, specs = prepare(tiny_sources)
    bad = replace(plan.profile, settings=plan.profile.settings + (("mla_slot_dtype", "int32"),))
    with pytest.raises(ValueError, match="approved settings"):
        compile_mla_cache(ir, replace(plan, profile=bad), set())
    with pytest.raises(ValueError, match="resident ownership"):
        resource_analysis(
            ir,
            specs,
            mla_cache=plan,
            resident_extras={plan.roots[0]: {plan.roots[-1] + ".latent_kv.storage"}},
        )


def test_conflicting_plan_for_history_write(tiny_sources):
    ir, plan, specs = prepare(tiny_sources)
    writer = plan.roots[-1] + ".latent_kv_write"
    duplicate = AccessPlan("bad", "fixture", (), (Access(writer + ".out", 6 * 1152),))
    with pytest.raises(ValueError, match="access plan conflict"):
        resource_analysis(ir, specs, access_plans={writer: duplicate}, mla_cache=plan)
