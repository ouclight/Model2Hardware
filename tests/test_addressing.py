"""F06-C active metadata fields, old charges and negative controls."""

from types import SimpleNamespace as Obj

import pytest

from model2hardware import addressing_consumer as consumer
from model2hardware.addressing import consumer_rows, producer_rows
from model2hardware.hybrid_pool import plan
from model2hardware.linear_path_sources import addressing_sources
from model2hardware.mla_cache import METADATA, MLACachePlan
from model2hardware.resource_analysis import metric
from model2hardware.runtime_profile import HYBRID_PROFILE, WEIGHTS_PROFILE, load_runtime_baseline

MLA = [*range(3, 92, 4), 92]
KDA = [i for i in range(93) if i not in MLA]


def test_receipt():
    receipt = addressing_sources()
    assert len(receipt["files"]) == 16 and receipt["purpose"] == "f06_addressing_sources"


@pytest.mark.parametrize("blocks", [4, 5, 6])
def test_grouped_preparation(blocks):
    rows = producer_rows("metadata", blocks, 4)
    assert len(rows) == 14
    assert sum(r["size_bytes"] for r in rows if r["direction"] == "read") == 84 + 4 * blocks
    assert sum(r["size_bytes"] for r in rows if r["direction"] == "write") == 44 + 4 * blocks
    assert not any(r["credited_bytes"] for r in rows)
    assert [r["size_bytes"] for r in rows if r["field"] == "block_tables"] == [4 * blocks, 16]


@pytest.mark.parametrize("blocks,groups", [(3, 4), (5, 3), (5.0, 4), (5, True)])
def test_bad_group_count(blocks, groups):
    with pytest.raises(ValueError):
        producer_rows("metadata", blocks, groups)


def fixture(tokens):
    entries = {}
    controls = []

    def add(node, r, w, partial=False):
        read = metric(r, "B", "fixture", "unit")
        if partial:
            read = read.model_copy(
                update=dict(status="incomplete", known_subtotal=r, value=None, reason="metadata")
            )
        entries[(node, "logical_read")] = read
        entries[(node, "logical_write")] = metric(w, "B", "fixture", "unit")

    add("d.metadata.addressing", None, None)
    for i in range(93):
        root = f"d.layer.{i:03d}.attention."
        if i in MLA:
            controls.append(root + "cache_append")
            add(root + "cache_append", 8, 0)
            add(root + "latent_kv_write", 0, 1152)
            add(root + "cache_read", tokens * 1152, 0, True)
        else:
            controls.append(root + "convolution.window")
            add(root + "convolution.window", 221188, 0)
            add(root + "conv_history_write", 0, 221184)
            add(root + "recurrence.state_float", 6291460, 0)
            add(root + "recurrent_write", 0, 6291456)
    return plan(tokens, KDA, MLA), entries, controls


@pytest.mark.parametrize(
    "n,pages", [(1, 1), (4097, 1), (5760, 1), (5761, 2), (8193, 2), (11521, 3)]
)
def test_boundary_credits(n, pages):
    rows = consumer_rows("d", n, *fixture(n))
    assert len(rows) == 210
    assert sum(r["credited_bytes"] for r in rows) == 744
    assert sum(r["size_bytes"] - r["credited_bytes"] for r in rows) == 96 * (pages + 1)
    assert sum(r["field"] == "state_indices" for r in rows) == 138
    assert sum(r["field"] == "slot_mappings" for r in rows) == 24


@pytest.mark.parametrize(
    "node,direction",
    [
        ("metadata.addressing", "read"),
        ("metadata.addressing", "write"),
        ("layer.000.attention.convolution.window", "read"),
        ("layer.092.attention.cache_append", "read"),
        ("layer.003.attention.cache_read", "read"),
        ("layer.001.attention.recurrence.state_float", "read"),
        ("layer.090.attention.recurrent_write", "write"),
        ("layer.091.attention.latent_kv_write", "write"),
        ("layer.089.attention.conv_history_write", "write"),
    ],
)
def test_missing_or_changed_charge(node, direction):
    case, entries, controls = fixture(1)
    key = ("d." + node, "logical_" + direction)
    entries[key] = metric(1, "B", "bad", "fault")
    with pytest.raises(ValueError):
        consumer_rows("d", 1, case, entries, controls)
    del entries[key]
    with pytest.raises(ValueError):
        consumer_rows("d", 1, case, entries, controls)


@pytest.mark.parametrize("fault", ["control", "duplicate", "pages", "selection", "manager"])
def test_bad_conditions(fault):
    case, entries, controls = fixture(1)
    if fault == "control":
        controls.pop()
    elif fault == "duplicate":
        controls.append(controls[0])
    elif fault == "pages":
        case["groups"][-1]["request_blocks"] = 2
    elif fault == "selection":
        case["selected"] = True
    else:
        case["manager_block_tokens"] = 16
    with pytest.raises(ValueError):
        consumer_rows("d", 1, case, entries, controls)


def hybrid(tokens):
    case, entries, controls = fixture(tokens)
    cache = MLACachePlan(
        tuple(f"d.layer.{i:03d}.attention" for i in MLA),
        tokens - 1,
        load_runtime_baseline(HYBRID_PROFILE),
    )
    regions = {
        k: (m, entries[k, "logical_write"]) for (k, d), m in entries.items() if d == "logical_read"
    }
    nodes = {}
    for root in cache.roots:
        key = root + ".cache_read"
        nodes[key] = Obj(
            parent_id=root,
            support="unsupported",
            operator="unexpanded.cache_read",
            label="old",
            unsupported_reason="old",
            evidence=[Obj(explanation="old")],
        )
        regions[key][0].reason = METADATA
    for m, base in zip(regions["d.metadata.addressing"], [84, 44], strict=True):
        m.status = "incomplete"
        m.known_subtotal = base + 4 * case["request_blocks"]
    return cache, nodes, regions, controls


@pytest.mark.parametrize(
    "tokens,per_layer",
    [
        (1, 8),
        (4097, 8),
        (5759, 8),
        (5760, 8),
        (5761, 12),
        (5762, 12),
        (8193, 12),
        (11520, 12),
        (11521, 16),
    ],
)
def test_hybrid_consumer_charges_once(tokens, per_layer):
    cache, nodes, regions, controls = hybrid(tokens)
    before = regions.copy()
    consumer.apply_consumers("d", cache, nodes, regions, controls)
    assert {k for k in regions if regions[k] != before[k]} == set(nodes)
    assert len(nodes) == 24
    for key, node in nodes.items():
        r, w = regions[key]
        assert r.status == "incomplete" and r.value is None
        assert r.known_subtotal == tokens * 1152 + per_layer
        assert r.formula_ref == consumer.FORMULA and r.reason == consumer.REASON
        assert "seq_lens 1 × 4 B" in r.evidence.explanation
        assert w.value == 0 and w.status == "known"
        assert node.support == "unsupported" and node.unsupported_reason == consumer.LABEL
    with pytest.raises(ValueError):
        consumer.apply_consumers("d", cache, nodes, regions, controls)


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "root",
        "history",
        "slot",
        "kda",
        "read",
        "write",
        "node",
        "reason",
        "producer_read",
        "producer_write",
        "missing",
        "control",
        "parent",
        "support",
    ],
)
def test_reject_drift_before_replacing_any_consumer(fault):
    cache, nodes, regions, controls = hybrid(4097)
    key = cache.roots[-1] + ".cache_read"
    if fault == "profile":
        cache = MLACachePlan(cache.roots, 4096, load_runtime_baseline(WEIGHTS_PROFILE))
    elif fault == "root":
        cache = MLACachePlan(cache.roots[:-1], 4096, cache.profile)
    elif fault == "history":
        cache = MLACachePlan(cache.roots, False, cache.profile)
    elif fault == "slot":
        regions[cache.roots[-1] + ".cache_append"][0].value = 4
    elif fault == "kda":
        regions["d.layer.000.attention.recurrence.state_float"][0].value -= 4
    elif fault == "read":
        regions[key][0].known_subtotal += 8
    elif fault == "write":
        regions[key][1].value = 4
    elif fault == "node":
        nodes.pop(key)
    elif fault == "reason":
        regions[key][0].reason = "already charged"
    elif fault.startswith("producer"):
        regions["d.metadata.addressing"][int(fault == "producer_write")].known_subtotal += 4
    elif fault == "missing":
        regions.pop("d.metadata.addressing")
    elif fault == "control":
        controls.pop()
    elif fault == "parent":
        nodes[key].parent_id = "other"
    else:
        nodes[key].support = "represented"
    before = regions.copy()
    with pytest.raises(ValueError):
        consumer.apply_consumers("d", cache, nodes, regions, controls)
    assert regions == before and all(n.label == "old" for n in nodes.values())
