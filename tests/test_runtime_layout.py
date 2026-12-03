"""Tiny independent payload/ownership tests; no runtime backend is selected or executed."""

import csv
import io
import json

import pytest
from test_checkpoint import PREFIX, install
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_resource_analysis import rows, synthetic_ir

from model2hardware.contracts import Artifact, Shape
from model2hardware.kimi3 import build_kimi3_decode
from model2hardware.resource_analysis import resource_analysis
from model2hardware.runtime_layout import kda_recurrence_boundary, plan_kimi3_runtime

tiny_sources = _tiny_sources_fixture


def runtime_plan(artifact, config):
    urls = {f.path: f.url for f in artifact.snapshot.code_sources[0].files}
    return plan_kimi3_runtime(artifact.ir, config, urls)


def test_conditional_boundary_matches_independent_scalar_payloads():
    plan = kda_recurrence_boundary(2, 4, activation_bytes=2, state_bytes=4, index_bytes=4)
    # QKV 24, gate 8, beta 2 elements; FP32 log 2 + bias 8;
    # state 2*4*4 elements and one int32 slot, each consumed once per boundary.
    assert sum(a["bytes"] for a in plan["reads"]) == 48 + 16 + 4 + 8 + 32 + 128 + 4
    assert sum(a["bytes"] for a in plan["writes"]) == 16 + 128
    assert plan["selected"] is False
    assert len([a for a in plan["writes"] if a["buffer"] == "state"]) == 1
    assert "outer" in plan["non_materialized"]


def test_default_boundary_does_not_infer_fp32_state_from_compute():
    plan = kda_recurrence_boundary(2, 4)
    assert sum(a["bytes"] or 0 for a in plan["reads"]) == 40
    assert all(a["bytes"] is None for a in plan["writes"])
    assert next(a for a in plan["reads"] if a["buffer"] == "state")["reason"]


@pytest.mark.parametrize(
    "heads,dim,width", [(0, 4, 2), (True, 4, 2), (2, -1, 2), (2, 4, 1), (2, 4, True)]
)
def test_conditional_boundary_rejects_invalid_dimensions_and_widths(heads, dim, width):
    with pytest.raises(ValueError):
        kda_recurrence_boundary(heads, dim, activation_bytes=width)


def test_missing_checkpoint_preserves_unknown_reads_and_copies(tiny_sources):
    artifact = build(tiny_sources)
    plan = runtime_plan(artifact, tiny_sources[4])
    phase = artifact.scenario.id + ".decode"
    assert plan.report["summary"]["active_access_plans"] == 9 * 3 + 4 * 2
    assert plan.report["summary"]["conditional_copy_storages"] == 9 * 2
    assert plan.report["summary"]["mandatory_read_known_subtotal"] == 0
    assert all(not region["selected"] for region in plan.report["conditional_boundaries"])
    result = rows(artifact.analysis)
    conv = phase + ".layer.000.attention.convolution"
    assert result[conv, "resident_capacity"].value is None
    assert result[conv + ".product", "logical_read"].value is None
    assert artifact.scenario.formats_and_conditions["kda_state_dtype"].value is None
    assert artifact.runtime_bindings == []


def test_fp32_conv_base_not_checkpoint_bytes_and_no_double_copy_read(tiny_sources, monkeypatch):
    # Synthetic BF16 checkpoint: 3 * 8 * 1 * 4 * 2 B, runtime base is FP32 (384 B).
    entries = [(PREFIX + f"self_attn.{q}_conv1d.weight", [8, 1, 4], "BF16", 64) for q in "qkv"]
    entries += [
        (PREFIX + "self_attn.A_log", [3], "F32", 12),
        (PREFIX + "self_attn.dt_bias", [8], "F32", 32),
    ]
    root, manifest, _, scenario, config = install(tiny_sources, monkeypatch, entries)
    artifact = build_kimi3_decode(scenario, sources_root=root, manifest_path=manifest)
    plan = runtime_plan(artifact, config)
    base = scenario.id + ".decode.layer.000.attention"
    tensor = next(t for t in artifact.ir.tensors if t.id == base + ".convolution.weight")
    storage = next(s for s in artifact.ir.storages if s.id == tensor.storage_id)
    assert storage.capacity.value == 384
    assert tensor.stored_shape.value == [24, 1, 4]
    assert tensor.storage_dtype.value == "FP32"
    assert tensor.compute_dtype.value is None
    copies = [s for s in artifact.ir.storages if s.id.startswith(base) and ".runtime." in s.id]
    assert len(copies) == 2 and all(s.capacity.value is None for s in copies)
    result = rows(artifact.analysis)
    assert result[scenario.id, "resident_capacity"].known_subtotal == 424  # 384+8+32.
    assert result[base + ".convolution", "resident_capacity"].value is None  # Extra copy unknown.
    assert result[base + ".convolution", "resident_capacity"].known_subtotal == 384
    assert result[scenario.id, "logical_read"].known_subtotal == 424  # Not base + copy.
    assert result[scenario.id, "logical_read"].value is None
    assert result[scenario.id, "logical_write"].value is None
    assert plan.report["summary"]["mandatory_read_known_subtotal"] == 424
    # Conditional numbers are not added to runtime capacity or activated plans.
    copy_rows = [
        r
        for r in plan.report["layouts"]
        if r["node_id"].startswith(base) and r["rule"] == "conditional_load_time_copy"
    ]
    assert sum(r["conditional_payload_bytes"] for r in copy_rows) == 384 + 16


def test_loading_views_zero_does_not_waive_gemm_reads(tiny_sources):
    artifact = build(tiny_sources)
    result = rows(artifact.analysis)
    base = artifact.scenario.id + ".decode.layer.003.attention"
    for node in ("w_uk", "w_uv"):
        assert result[base + "." + node, "logical_read"].value == 0
        assert result[base + "." + node, "logical_write"].value == 0
    for node in ("q_absorb", "v_expand", "cache_append"):
        assert result[base + "." + node, "logical_read"].value is None


def test_runtime_planning_is_idempotent_and_roundtrips(tiny_sources):
    artifact = build(tiny_sources)
    before = artifact.model_dump(mode="json")
    first = runtime_plan(artifact, tiny_sources[4]).report
    second = runtime_plan(artifact, tiny_sources[4]).report
    assert first == second
    assert artifact.model_dump(mode="json") == before
    assert Artifact.model_validate(before).model_dump(mode="json") == before


def test_layout_rejects_wrong_parameter_shape(tiny_sources):
    artifact = build(tiny_sources)
    tensor = next(
        t for t in artifact.ir.tensors if t.id.endswith("layer.000.attention.recurrence.A_log")
    )
    tensor.shape = Shape(value=[3], reason=None)
    with pytest.raises(ValueError, match="shape/consumer"):
        runtime_plan(artifact, tiny_sources[4])


def test_conflicting_extra_storage_rejected(tiny_sources):
    artifact = build(tiny_sources)
    storage = next(s for s in artifact.ir.storages if ".runtime." in s.id)
    storage.capacity.reason = "conflict"
    with pytest.raises(ValueError, match="conflicting"):
        runtime_plan(artifact, tiny_sources[4])


def test_extra_resident_ownership_is_set_union_not_repeated_sum(payload):
    ir, specs = synthetic_ir(payload, branches=True)
    extra = ir.storages[1].model_copy(deep=True)
    extra.id = "extra"
    ir.storages.append(extra)
    result = rows(
        resource_analysis(ir, specs, resident_extras={"matmul": {"extra"}, "matmul2": {"extra"}})
    )
    assert result["matmul", "resident_capacity"].value == 48
    assert result["synthetic", "resident_capacity"].value == 48  # Base + extra, not 3 copies.


@pytest.mark.parametrize(
    "node,storage", [("absent", "sw"), ("matmul", "missing"), ("matmul", "sx")]
)
def test_invalid_extra_resident_ownership_rejected(payload, node, storage):
    ir, specs = synthetic_ir(payload)
    with pytest.raises(ValueError, match="ownership"):
        resource_analysis(ir, specs, resident_extras={node: {storage}})


def test_developer_report_csv_roundtrips(tiny_sources):
    from scripts.audit_kimi3_runtime import audit_csv

    artifact = build(tiny_sources)
    report = runtime_plan(artifact, tiny_sources[4]).report
    table = list(csv.DictReader(io.StringIO(audit_csv(report))))
    for key in ("layouts", "access_plans", "conditional_boundaries"):
        assert [
            json.loads(row["details_json"]) for row in table if row["record_kind"] == key
        ] == json.loads(json.dumps(report[key]))
