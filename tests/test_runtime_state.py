"""Independent RI-A03/A04 formulas and strict, idempotent state/copy application."""

from dataclasses import replace

import pytest
from test_checkpoint import PREFIX, install
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_runtime_baseline import baseline_sources as _baseline_sources_fixture
from test_runtime_integration import selected, selected_build

from model2hardware.contracts import KnownText, Shape
from model2hardware.resource_analysis import resource_analysis
from model2hardware.runtime_profile import load_runtime_baseline
from model2hardware.runtime_state import STATE_SCOPE, apply_kda_state_capacity
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny_sources_fixture
baseline_sources = _baseline_sources_fixture
ATTN = "kimi3.decode.baseline.decode.layer.000.attention"


def metric(artifact, node_id, name="resident_capacity"):
    return next(
        r.metric for r in artifact.analysis.metrics if r.node_id == node_id and r.name == name
    )


def state_storages(artifact):
    return [
        s
        for s in artifact.ir.storages
        if s.id.endswith((".conv_history.storage", ".recurrent.storage"))
    ]


def extras(artifact):
    return {
        s.id.removesuffix(".runtime.decode_weight"): {s.id}
        for s in artifact.ir.storages
        if s.id.endswith(".runtime.decode_weight")
    }


def apply(artifact, fixture, *, profile=None, owners=None):
    sources = load_kimi3_sources(fixture[0], fixture[1])
    return apply_kda_state_capacity(
        artifact.ir,
        sources.text_config,
        profile or load_runtime_baseline(),
        artifact.snapshot.code_sources[0].files,
        extras(artifact) if owners is None else owners,
    )


def test_independent_state_shapes_payloads_alias_dedup_and_parent_scope(baseline_sources):
    artifact = selected_build(baseline_sources)
    tensors = {t.id: t for t in artifact.ir.tensors}
    states = state_storages(artifact)
    assert len(states) == 18
    for state in states:
        conv = state.id.endswith(".conv_history.storage")
        payload, shape, dtype = (144, [3, 24], "BF16") if conv else (128, [2, 4, 4], "FP32")
        cap = state.capacity
        assert (cap.value, cap.status, cap.known_subtotal) == (None, "incomplete", payload)
        assert "完整池" in cap.reason and cap.evidence.status == "conditional"
        aliases = [t for t in tensors.values() if t.storage_id == state.id]
        assert len(aliases) == 2
        assert {t.role for t in aliases} == {"state_input", "state_output"}
        for tensor in aliases:
            assert tensor.stored_shape.value == shape and tensor.storage_dtype.value == dtype
            assert tensor.compute_dtype.value is None and tensor.accumulation_dtype.value is None
            proof = tensor.evidence[-1]
            assert "活动 slot" in proof.explanation and "backing pool" in proof.explanation
            source = next(
                f for f in artifact.snapshot.code_sources[0].files if f.url == proof.reference
            )
            assert any(source.sha256 in text for text in proof.assumptions)
    # Independent 9 * (3*2*4*3*2 + 2*4*4*4); aliases do not double this.
    root = metric(artifact, artifact.scenario.id)
    assert root.value is None and root.status == "incomplete" and root.known_subtotal == 2448
    assert metric(artifact, ATTN).known_subtotal == 272
    for node in (
        artifact.scenario.id,
        artifact.scenario.id + ".decode",
        ATTN.rsplit(".", 1)[0],
        ATTN,
        ATTN + ".recurrence",
        ATTN + ".recurrent_write",
    ):
        cap = metric(artifact, node)
        assert STATE_SCOPE in cap.reason and STATE_SCOPE in cap.evidence.explanation
    assert STATE_SCOPE not in metric(artifact, ATTN + ".q_proj").evidence.explanation


def test_only_named_copies_zero_other_weights_and_workspace_unchanged(baseline_sources):
    old, new = build(baseline_sources), selected_build(baseline_sources)
    original = {s.id: s for s in old.ir.storages}
    copies = [s for s in new.ir.storages if s.id.endswith(".runtime.decode_weight")]
    assert len(copies) == 18 and len(new.ir.storages) == len(old.ir.storages)
    assert set(extras(new)) == {s.id.removesuffix(".runtime.decode_weight") for s in copies}
    for storage in copies:
        assert storage.category == "weight"
        assert (
            storage.capacity.value,
            storage.capacity.status,
            storage.capacity.known_subtotal,
        ) == (0, "known", None)
        assert "不分配该额外副本" in storage.capacity.evidence.explanation
        assert "false" in storage.capacity.evidence.explanation
        assert not any(t.storage_id == storage.id for t in new.ir.tensors)
    for storage in new.ir.storages:
        if storage not in copies and storage not in state_storages(new):
            assert storage == original[storage.id]
    # Norm is not fully verified, nor are projection/activation formats or state addressing.
    assert metric(new, ATTN + ".output_norm").value is None
    assert new.scenario.formats_and_conditions["state_index_dtype"].value is None
    for row in new.analysis.metrics:
        if row.name in {"logical_read", "logical_write"} and row.node_id in {
            ATTN + ".convolution.product",
            ATTN + ".output_norm.square",
        }:
            old_metric = metric(old, row.node_id, row.name)
            assert (row.metric.value, row.metric.known_subtotal, row.metric.status) == (
                old_metric.value,
                old_metric.known_subtotal,
                old_metric.status,
            )


def test_reapplication_idempotent_and_capacity_not_trusted(baseline_sources):
    artifact = selected_build(baseline_sources)
    original = artifact.model_dump_json()
    notes = apply(artifact, baseline_sources)
    assert len(notes) == 18 and artifact.model_dump_json() == original
    for storage in [
        *state_storages(artifact),
        *[s for s in artifact.ir.storages if s.id.endswith(".runtime.decode_weight")],
    ]:
        storage.capacity.status = "known"
        storage.capacity.value = 999999
        storage.capacity.known_subtotal = None
        storage.capacity.reason = None
    apply(artifact, baseline_sources)
    assert artifact.model_dump_json() == original


def test_zero_copy_keeps_known_base_weights_and_parameter_reads(baseline_sources, monkeypatch):
    entries = [(PREFIX + f"self_attn.{q}_conv1d.weight", [8, 1, 4], "BF16", 64) for q in "qkv"]
    entries += [
        (PREFIX + "self_attn.A_log", [3], "F32", 12),
        (PREFIX + "self_attn.dt_bias", [8], "F32", 32),
    ]
    install(baseline_sources, monkeypatch, entries)
    old, new = build(baseline_sources), selected_build(baseline_sources)
    base_id = next(t.storage_id for t in new.ir.tensors if t.id == ATTN + ".convolution.weight")
    base = next(s for s in new.ir.storages if s.id == base_id)
    assert base.capacity.value == 384  # Runtime FP32, not 192 checkpoint BF16 bytes.
    assert base == next(s for s in old.ir.storages if s.id == base_id)
    assert metric(new, ATTN + ".convolution.product", "logical_read").known_subtotal == 384
    assert metric(new, ATTN + ".recurrence.a_exp", "logical_read").value == 8
    assert metric(new, ATTN + ".recurrence.gate_bias", "logical_read").known_subtotal == 32
    assert (
        metric(new, new.scenario.id).known_subtotal - metric(old, old.scenario.id).known_subtotal
        == 2448
    )


def test_late_failure_leaves_earlier_unprocessed_states_unchanged(baseline_sources):
    artifact = build(baseline_sources)
    copies = [s for s in artifact.ir.storages if s.id.endswith(".runtime.decode_weight")]
    copies[-1].category = "workspace"
    original = artifact.model_dump_json()
    with pytest.raises(ValueError, match="optional copy"):
        apply(artifact, baseline_sources)
    assert artifact.model_dump_json() == original


@pytest.mark.parametrize("history,rate", [(0, 1.0), (8191, 123.5)])
def test_history_and_rate_do_not_change_state_payload(baseline_sources, history, rate):
    artifact = selected_build(
        baseline_sources, selected(baseline_sources, history=history, rate=rate)
    )
    assert sum(s.capacity.known_subtotal for s in state_storages(artifact)) == 2448


@pytest.mark.parametrize(
    "change",
    [
        "shape",
        "role",
        "alias",
        "category",
        "dtype",
        "layout",
        "write",
        "reader",
        "extra_alias",
        "missing_tensor",
        "missing_module",
        "copy_category",
        "copy_tensor",
        "missing_copy",
        "copy_owner",
        "copy_double_owner",
    ],
)
def test_invalid_state_or_copy_fails_before_any_mutation(baseline_sources, change):
    artifact = selected_build(baseline_sources)
    tensors = {t.id: t for t in artifact.ir.tensors}
    nodes = {n.id: n for n in artifact.ir.nodes}
    storage = next(s for s in state_storages(artifact) if ".recurrent." in s.id)
    before, after = tensors[ATTN + ".recurrent.before"], tensors[ATTN + ".recurrent_write.out"]
    copy_id = ATTN + ".convolution.runtime.decode_weight"
    copy = next(s for s in artifact.ir.storages if s.id == copy_id)
    owners = extras(artifact)
    if change == "shape":
        after.shape = Shape(value=[1, 2, 4, 3], reason=None)
    elif change == "role":
        after.role = "intermediate"
    elif change == "alias":
        after.storage_id = tensors[ATTN + ".conv_history.before"].storage_id
    elif change == "category":
        storage.category = "workspace"
    elif change == "dtype":
        before.storage_dtype = KnownText(value="BF16", reason=None)
    elif change == "layout":
        before.stored_shape = Shape(value=[1, 2, 4, 4], reason=None)
    elif change == "write":
        nodes[after.producer].operator = "identity"
    elif change == "reader":
        before.consumers = []
    elif change == "extra_alias":
        tensors[ATTN + ".q_proj.out"].storage_id = storage.id
    elif change == "missing_tensor":
        artifact.ir.tensors.remove(after)
    elif change == "missing_module":
        artifact.ir.nodes.remove(nodes[ATTN])
    elif change == "copy_category":
        copy.category = "workspace"
    elif change == "copy_tensor":
        tensors[ATTN + ".q_proj.out"].storage_id = copy_id
    elif change == "missing_copy":
        artifact.ir.storages.remove(copy)
    elif change == "copy_owner":
        owners[ATTN + ".convolution"] = set()
    elif change == "copy_double_owner":
        owners[ATTN + ".output_norm"].add(copy_id)
    original = artifact.model_dump_json()
    with pytest.raises(ValueError, match="KDA"):
        apply(artifact, baseline_sources, owners=owners)
    assert artifact.model_dump_json() == original


@pytest.mark.parametrize(
    "key,value",
    [
        ("kda_decode_backend", "cuda"),
        ("kda_spec_decode_backend", "flashinfer"),
        ("tensor_parallel_size", True),
        ("mamba_cache_dtype", "float32"),
    ],
)
def test_unapproved_internal_profile_cannot_zero_copies(baseline_sources, key, value):
    artifact = selected_build(baseline_sources)
    profile = load_runtime_baseline()
    settings = dict(profile.settings)
    settings[key] = value
    with pytest.raises(ValueError, match="approved"):
        apply(
            artifact,
            baseline_sources,
            profile=replace(profile, settings=tuple(sorted(settings.items()))),
        )


@pytest.mark.parametrize(
    "sid,note", [("missing", "scope"), ("activation", "scope"), ("persistent", " ")]
)
def test_capacity_scope_references_are_validated(baseline_sources, sid, note):
    artifact = selected_build(baseline_sources)
    if sid == "activation":
        sid = next(s.id for s in artifact.ir.storages if s.category == "activation")
    elif sid == "persistent":
        sid = state_storages(artifact)[0].id
    with pytest.raises(ValueError, match="resident scope"):
        resource_analysis(artifact.ir, {}, resident_scope_notes={sid: note})
