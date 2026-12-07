"""RI-A05/A06: independently enumerated boundary totals and adversarial coverage."""

from dataclasses import replace

import pytest
from test_checkpoint import PREFIX, install
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_runtime_baseline import baseline_sources as _baseline_sources_fixture
from test_runtime_integration import selected, selected_build

from model2hardware.access_regions import BoundaryAccess, compile_regions
from model2hardware.contracts import Shape
from model2hardware.kda_access import kda_access_regions
from model2hardware.resource_analysis import Access, AccessPlan, resource_analysis
from model2hardware.runtime_layout import plan_kimi3_runtime
from model2hardware.runtime_profile import load_runtime_baseline
from model2hardware.runtime_state import apply_kda_state_capacity
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny_sources_fixture
baseline_sources = _baseline_sources_fixture


@pytest.fixture
def region_case(baseline_sources, monkeypatch):
    install(
        baseline_sources,
        monkeypatch,
        [
            (PREFIX + "self_attn.A_log", [3], "F32", 12),
            (PREFIX + "self_attn.dt_bias", [8], "F32", 32),
        ],
    )
    artifact = build(baseline_sources)
    source = load_kimi3_sources(baseline_sources[0], baseline_sources[1])
    files = source.snapshot.code_sources[0].files
    plan = plan_kimi3_runtime(artifact.ir, source.text_config, {f.path: f.url for f in files})
    profile = load_runtime_baseline()
    apply_kda_state_capacity(artifact.ir, source.text_config, profile, files, plan.resident_extras)
    regions = kda_access_regions(artifact.ir, source.text_config, source.checkpoint, profile, files)
    return artifact, source, plan.access_plans, regions


def amount(metric):
    return metric.value if metric.value is not None else metric.known_subtotal or 0


def totals(metrics, region):
    ids = {m.id for m in region.members}
    return tuple(sum(amount(v[i]) for k, v in metrics.items() if k in ids) for i in (0, 1))


def test_independent_boundary_mapping_totals_replacement_and_zero_scope(region_case):
    artifact, _, plans, regions = region_case
    remaining, metrics = compile_regions(artifact.ir, plans, regions)
    assert len(regions) == 9 and all(len(r.members) == 33 for r in regions)
    assert len(metrics) == 297 and len(remaining) == len(plans) - 18
    region = regions[0]
    assert totals(metrics, region) == (168, 128)  # 8 + 32 + 128; output/index/activations unknown.
    assert [(a.buffer, a.start, a.elements, a.bytes) for a in region.accesses] == [
        ("packed_qkv", 0, 8, None),
        ("packed_qkv", 8, 8, None),
        ("packed_qkv", 16, 8, None),
        ("raw_g", 0, 8, None),
        ("raw_beta", 0, 2, None),
        ("A_log", 0, 2, 8),
        ("dt_bias", 0, 8, 32),
        ("state", 0, 32, 128),
        ("state_indices", 0, 1, None),
        ("out", 0, 8, None),
        ("state", 0, 32, 128),
    ]
    root, attn = region.root, region.root.rsplit(".", 1)[0]
    assert metrics[root + ".state_float"][0].known_subtotal == 128
    assert "state_indices" in metrics[root + ".state_float"][0].reason
    assert "to(int64)" in metrics[root + ".state_float"][0].reason
    assert metrics[root + ".q_l2.cast"][0].value is None  # unknown is never known zero
    assert metrics[root + ".a_exp"][0].value == 8  # no padded A_log tail
    assert metrics[root + ".gate_bias"][0].known_subtotal == 32
    assert metrics[region.sibling][1].value == 128
    assert metrics[root + ".cast_back"][1].value is None
    for name in ("update", "readout", "state_decay", "prediction", "outer"):
        assert [v.value for v in metrics[root + "." + name]] == [0, 0]
    assert attn + ".convolution.product" in remaining
    assert attn + ".conv_history_write" not in metrics
    assert attn + ".output_norm.square" not in metrics
    for key, pair in metrics.items():
        for direction, value in zip(("read", "write"), pair, strict=True):
            assert "region=" in value.evidence.explanation
            assert (
                key in value.evidence.explanation
                and f"direction={direction}" in value.evidence.explanation
            )
            assert value.evidence.status == "conditional"
    assert len(metrics[root + ".a_exp"][0].evidence.assumptions) == 5


@pytest.mark.parametrize(
    "widths,expected",
    [
        ({"packed_qkv": 2, "raw_g": 2, "raw_beta": 2, "state_indices": 4, "out": 2}, (240, 144)),
        ({"packed_qkv": 2, "raw_g": 4, "raw_beta": 1, "state_indices": 2, "out": 8}, (252, 192)),
    ],
)
def test_isolated_explicit_width_formula_does_not_fill_product(region_case, widths, expected):
    artifact, _, plans, regions = region_case
    region = regions[0]
    synthetic = replace(
        region,
        accesses=tuple(
            replace(a, element_bytes=widths[a.buffer], reason=None) if a.buffer in widths else a
            for a in region.accesses
        ),
    )
    _, metrics = compile_regions(artifact.ir, plans, (synthetic,))
    assert totals(metrics, synthetic) == expected
    assert all(m.status == "known" for pair in metrics.values() for m in pair)
    assert next(a for a in region.accesses if a.buffer == "state_indices").bytes is None


@pytest.mark.parametrize("history,rate", [(0, 1.0), (8191, 123.5)])
def test_rate_and_history_do_not_change_kda_boundary_bytes(baseline_sources, history, rate):
    baseline = selected_build(baseline_sources)
    changed = selected_build(
        baseline_sources, selected(baseline_sources, history=history, rate=rate)
    )

    def boundary_rows(artifact):
        return [
            row.model_dump()
            for row in artifact.analysis.metrics
            if row.name in {"logical_read", "logical_write"}
            and "region=" in row.metric.evidence.explanation
        ]

    expected = boundary_rows(baseline)
    assert len(expected) == 9 * 33 * 2
    assert boundary_rows(changed) == expected


def test_product_parent_totals_unknowns_and_arithmetic_unchanged(region_case, baseline_sources):
    old, _, _, _ = region_case
    new = selected_build(baseline_sources)
    oldrows = {(r.node_id, r.name): r.metric for r in old.analysis.metrics}
    rows = {(r.node_id, r.name): r.metric for r in new.analysis.metrics}
    root = new.scenario.id
    assert amount(rows[root, "logical_read"]) - amount(oldrows[root, "logical_read"]) == 1152
    assert amount(rows[root, "logical_write"]) - amount(oldrows[root, "logical_write"]) == 1152
    assert rows[root, "logical_read"].value is rows[root, "logical_write"].value is None
    attn = root + ".decode.layer.000.attention"
    assert rows[attn + ".recurrence", "logical_write"].known_subtotal == 0
    assert rows[attn + ".recurrent_write", "logical_write"].value == 128
    for key, value in rows.items():
        if key[1] in {"macs", "flops", "special_operations"}:
            assert value == oldrows[key]
    assert new.ir.tensors == old.ir.tensors  # region compilation does not change tensors/storage
    assert new.ir.storages == old.ir.storages
    assert new.runtime_bindings == [] and new.analysis.completeness == "partial"


@pytest.mark.parametrize(
    "change",
    [
        "missing_member",
        "duplicate_member",
        "missing_sibling",
        "overlap_region",
        "duplicate_access",
        "overlap_range",
        "gap_range",
        "missing_access",
        "extra_packed",
        "wrong_owner",
        "wrong_elements",
        "runtime_tensor",
        "missing_index",
        "extra_runtime",
        "wrong_index_owner",
        "replacement_missing",
        "replacement_extra",
        "unexpected_plan",
    ],
)
def test_invalid_regions_fail_without_mutation(region_case, change):
    artifact, _, plans, regions = region_case
    region, other = regions[0], regions[1:]
    original_ir, original_plans = artifact.ir.model_dump_json(), plans.copy()
    if change == "missing_member":
        region = replace(region, members=region.members[1:])
    elif change == "duplicate_member":
        region = replace(region, members=region.members + (region.members[0],))
    elif change == "missing_sibling":
        region = replace(region, members=region.members[:-1])
    elif change == "overlap_region":
        other = (replace(region, id=region.id + ".overlap"),)
    elif change == "duplicate_access":
        region = replace(region, accesses=region.accesses + (region.accesses[0],))
    elif change in {
        "overlap_range",
        "gap_range",
        "wrong_owner",
        "wrong_elements",
        "runtime_tensor",
    }:
        access = region.accesses[1]
        fields = {
            "overlap_range": {"start": 0},
            "gap_range": {"start": 99},
            "wrong_owner": {"owner": region.root + ".update"},
            "wrong_elements": {"elements": 7},
            "runtime_tensor": {"tensor_id": None},
        }[change]
        region = replace(
            region, accesses=(region.accesses[0], replace(access, **fields), *region.accesses[2:])
        )
    elif change == "missing_access":
        region = replace(region, accesses=region.accesses[1:])
    elif change == "extra_packed":
        region = replace(
            region, accesses=region.accesses + (replace(region.accesses[0], elements=24),)
        )
    elif change == "missing_index":
        region = replace(
            region, accesses=tuple(a for a in region.accesses if a.buffer != "state_indices")
        )
    elif change == "extra_runtime":
        region = replace(
            region, accesses=region.accesses + (replace(region.accesses[8], buffer="other"),)
        )
    elif change == "wrong_index_owner":
        region = replace(
            region,
            accesses=tuple(
                replace(a, owner=region.root + ".update") if a.buffer == "state_indices" else a
                for a in region.accesses
            ),
        )
    elif change == "replacement_missing":
        region = replace(region, replaced_plan_ids=())
    elif change == "replacement_extra":
        region = replace(region, replaced_plan_ids=region.replaced_plan_ids + (region.sibling,))
    elif change == "unexpected_plan":
        plans = {**plans, region.sibling: next(iter(plans.values()))}
    with pytest.raises(ValueError):
        compile_regions(artifact.ir, plans, (region, *other))
    assert artifact.ir.model_dump_json() == original_ir
    assert original_plans == region_case[2]


@pytest.mark.parametrize(
    "change", ["operator", "parent", "shape", "input", "external_consumer", "unsupported"]
)
def test_actual_graph_changes_are_not_silently_zeroed(region_case, change):
    artifact, _, plans, regions = region_case
    region = regions[0]
    nodes, tensors = {n.id: n for n in artifact.ir.nodes}, {t.id: t for t in artifact.ir.tensors}
    node, out = nodes[region.root + ".update"], tensors[region.root + ".update.out"]
    if change == "operator":
        node.operator = "subtract"
    elif change == "parent":
        node.parent_id = region.root + ".q_l2"
    elif change == "shape":
        out.shape = Shape(value=[1, 2, 4, 3], reason=None)
    elif change == "input":
        tensors[region.root + ".outer.out"].consumers.remove(node.id)
    elif change == "external_consumer":
        out.consumers.append(region.root.rsplit(".", 1)[0] + ".output_norm.square")
    else:
        node.support, node.unsupported_reason = "unsupported", "synthetic missing proof"
    with pytest.raises(ValueError):
        compile_regions(artifact.ir, plans, regions)


def test_capacity_tampering_missing_metadata_and_idempotence(region_case):
    artifact, source, plans, regions = region_case
    expected = compile_regions(artifact.ir, plans, regions)
    for storage in artifact.ir.storages:
        storage.capacity.value = None
        storage.capacity.status = "unknown"
        storage.capacity.known_subtotal = None
        storage.capacity.reason = "do not trust mutable capacity"
    regenerated = kda_access_regions(
        artifact.ir,
        source.text_config,
        source.checkpoint,
        load_runtime_baseline(),
        source.snapshot.code_sources[0].files,
    )
    assert regenerated == regions and compile_regions(artifact.ir, plans, regenerated) == expected
    assert compile_regions(artifact.ir, plans, regions) == expected
    missing = replace(source.checkpoint, entries={})
    regions = kda_access_regions(
        artifact.ir,
        source.text_config,
        missing,
        load_runtime_baseline(),
        source.snapshot.code_sources[0].files,
    )
    _, metrics = compile_regions(artifact.ir, plans, regions)
    assert totals(metrics, regions[0]) == (128, 128)
    assert metrics[regions[0].root + ".a_exp"][0].status == "incomplete"


def test_ordinary_plan_cannot_borrow_unrelated_runtime_tensor(region_case):
    artifact, _, plans, regions = region_case
    key = regions[0].root.rsplit(".", 1)[0] + ".convolution.product"
    invalid = AccessPlan("bad synthetic", "test", (Access("not_a_tensor", 4),), ())
    with pytest.raises(ValueError, match="unrelated tensor"):
        resource_analysis(artifact.ir, {}, {**plans, key: invalid}, access_regions=regions)


@pytest.mark.parametrize(
    "change",
    [
        "alias",
        "state_dtype",
        "state_shape",
        "parameter_dtype",
        "parameter_shape",
        "profile",
        "source",
    ],
)
def test_source_binding_and_state_conditions_fail_closed(region_case, change):
    artifact, source, plans, regions = region_case
    profile, checkpoint = load_runtime_baseline(), source.checkpoint
    files = source.snapshot.code_sources[0].files
    tensors = {t.id: t for t in artifact.ir.tensors}
    root = regions[0].root
    before = tensors[root.removesuffix(".recurrence") + ".recurrent.before"]
    if change == "alias":
        before.storage_id = tensors[root + ".A_log"].storage_id
    elif change == "state_dtype":
        before.storage_dtype.value = "BF16"
    elif change == "state_shape":
        before.stored_shape = Shape(value=[2, 4, 3], reason=None)
    elif change in {"parameter_dtype", "parameter_shape"}:
        key = PREFIX + "self_attn.A_log"
        field = {"dtype": "BF16"} if change == "parameter_dtype" else {"shape": (1,)}
        checkpoint = replace(
            checkpoint,
            entries={**checkpoint.entries, key: replace(checkpoint.entries[key], **field)},
        )
    elif change == "profile":
        settings = dict(profile.settings)
        settings["kda_decode_backend"] = "cuda"
        profile = replace(profile, settings=tuple(sorted(settings.items())))
    else:
        files = []
    with pytest.raises(ValueError):
        kda_access_regions(artifact.ir, source.text_config, checkpoint, profile, files)
    if change in {"alias", "state_dtype", "state_shape"}:
        with pytest.raises(ValueError):
            compile_regions(artifact.ir, plans, regions)


@pytest.mark.parametrize(
    "fields",
    [
        {"elements": 0},
        {"start": -1},
        {"element_bytes": True},
        {"reason": ""},
        {"direction": "wrong"},
    ],
)
def test_bad_boundary_fields_fail(fields):
    base = BoundaryAccess("test", "read", 0, 1, "owner", None, None, "unknown")
    with pytest.raises(ValueError):
        replace(base, **fields)
