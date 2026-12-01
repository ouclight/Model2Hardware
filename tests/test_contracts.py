import json
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from model2hardware.contracts import (
    AnalysisResult,
    Artifact,
    DeviceCatalog,
    KnownText,
    Metric,
    ModelSnapshot,
    NodeMetric,
    RuntimeBinding,
    Scenario,
    Shape,
    SourceFile,
)
from model2hardware.devices import empty_catalog, recommend


def test_synthetic_roundtrip(payload):
    artifact = Artifact.model_validate(payload)
    assert Artifact.model_validate_json(artifact.model_dump_json()) == artifact
    assert artifact.snapshot is None
    assert artifact.semantic_coverage == "not_verified"
    assert artifact.analysis is None
    assert artifact.ir.storages[1].capacity.value == 24
    assert artifact.ir.tensors[1].shape.value == [4, 3]


@pytest.mark.parametrize(
    "field,value",
    [
        ("phase", "prefill"),
        ("batch_size", 2),
        ("batch_size", True),
        ("batch_size", "1"),
        ("current_tokens", 2),
        ("history_tokens", -1),
        ("history_tokens", 1.5),
        ("history_tokens", 16),
        ("max_sequence_tokens", 0),
        ("target_tokens_per_second", 0),
        ("target_tokens_per_second", -1),
        ("target_tokens_per_second", True),
        ("target_tokens_per_second", "10"),
        ("target_tokens_per_second", float("nan")),
        ("target_tokens_per_second", float("inf")),
        ("token_rate_scope", "aggregate"),
        ("output_boundary", "unspecified"),
        ("analysis_plan", " "),
        ("typo", 1),
    ],
)
def test_invalid_scenario(payload, field, value):
    payload["scenario"][field] = value
    with pytest.raises(ValidationError):
        Artifact.model_validate(payload)


@pytest.mark.parametrize("history", [0, 15])
def test_sequence_edges(payload, history):
    payload["scenario"]["history_tokens"] = history
    Artifact.model_validate(payload)


def test_invalid_fixture():
    path = Path(__file__).parent / "fixtures" / "invalid_scenario.json"
    with pytest.raises(ValidationError, match="exceeds max_sequence_tokens"):
        Scenario.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "record",
    [
        {"value": None, "reason": None},
        {"value": None, "reason": " "},
        {"value": "BF16", "reason": "unknown"},
        {"value": 0, "reason": None},
    ],
)
def test_unknown_requires_explicit_reason(record):
    with pytest.raises(ValidationError):
        KnownText.model_validate(record)


def test_dtype_unknown_not_bf16(payload):
    payload["ir"]["tensors"][0]["compute_dtype"] = {"value": None, "reason": "未核验"}
    artifact = Artifact.model_validate(payload)
    assert artifact.ir.tensors[0].compute_dtype.value is None


def test_storage_shape_not_logical_shape(payload):
    tensor = payload["ir"]["tensors"][0]
    tensor["shape"]["value"] = [96]
    tensor["stored_shape"]["value"] = [128]
    artifact = Artifact.model_validate(payload)
    assert artifact.ir.tensors[0].shape.value == [96]
    assert artifact.ir.tensors[0].stored_shape.value == [128]


@pytest.mark.parametrize("shape", [[True], [-1], ["128"], [1.2]])
def test_invalid_shape(shape):
    with pytest.raises(ValidationError):
        Shape(value=shape, reason=None)


def test_unknown_metric_and_partial_sum(payload):
    metric = deepcopy(payload["ir"]["storages"][0]["capacity"])
    metric.update(value=None, status="incomplete", reason="部分未知", known_subtotal=8)
    parsed = Metric.model_validate(metric)
    assert parsed.value is None and parsed.known_subtotal == 8
    metric["value"] = 8
    with pytest.raises(ValidationError):
        Metric.model_validate(metric)


@pytest.mark.parametrize(
    "updates",
    [
        {"value": None},
        {"value": -1},
        {"value": True},
        {"value": float("inf")},
        {"status": "unknown"},
        {"known_subtotal": 0},
        {"formula_ref": None},
        {"reason": "?"},
    ],
)
def test_invalid_metric(payload, updates):
    metric = payload["ir"]["storages"][0]["capacity"]
    metric.update(updates)
    with pytest.raises(ValidationError):
        Metric.model_validate(metric)


@pytest.mark.parametrize("unit", ["MAC", "FLOPs", "B", "count"])
def test_counts_and_bytes_must_be_integer(payload, unit):
    metric = payload["ir"]["storages"][0]["capacity"]
    metric.update(unit=unit, value=1.5)
    with pytest.raises(ValidationError, match="integer values"):
        Metric.model_validate(metric)


def test_known_metric_needs_non_unknown_evidence(payload):
    metric = payload["ir"]["storages"][0]["capacity"]
    metric["evidence"]["status"] = "unknown"
    with pytest.raises(ValidationError, match="unknown evidence"):
        Metric.model_validate(metric)


def test_zero_is_not_unknown(payload):
    metric = payload["ir"]["storages"][0]["capacity"]
    metric["value"] = 0
    assert Metric.model_validate(metric).value == 0
    metric.update(value=None, status="unknown", reason="未解析", formula_ref=None)
    assert Metric.model_validate(metric).value is None


def test_unknown_and_scalar_shape():
    assert Shape(value=None, reason="未解析").value is None
    assert Shape(value=[], reason=None).value == []
    with pytest.raises(ValidationError):
        Shape(value=None, reason=None)


def test_result_precision_units_and_incomplete(payload):
    metric = deepcopy(payload["ir"]["storages"][0]["capacity"])
    metric.update(value=24, unit="FLOPs", formula_ref="F-MATMUL-1")
    row = {
        "node_id": "matmul",
        "name": "flops",
        "precision": {"value": "BF16/FP32", "reason": None},
        "metric": metric,
    }
    result = {
        "formula_version": "draft.1",
        "completeness": "complete_for_reported_metrics",
        "metrics": [row],
    }
    AnalysisResult.model_validate(result)
    metric["unit"] = "MAC"
    with pytest.raises(ValidationError, match="unit disagree"):
        NodeMetric.model_validate(row)
    metric.update(value=None, unit="FLOPs", status="unknown", reason="待核验")
    with pytest.raises(ValidationError, match="nonempty known metrics"):
        AnalysisResult.model_validate(result)
    result["completeness"] = "partial"
    AnalysisResult.model_validate(result)


def test_result_references_duplicates_and_support(payload):
    metric = deepcopy(payload["ir"]["storages"][0]["capacity"])
    metric.update(value=24, unit="FLOPs", formula_ref="F-MATMUL-1")
    row = {
        "node_id": "missing",
        "name": "flops",
        "precision": {"value": "BF16/FP32", "reason": None},
        "metric": metric,
    }
    result = {
        "formula_version": "draft.1",
        "completeness": "complete_for_reported_metrics",
        "metrics": [row],
    }
    payload["analysis"] = result
    with pytest.raises(ValidationError, match="analysis references a missing node"):
        Artifact.model_validate(payload)
    row["node_id"] = "matmul"
    Artifact.model_validate(payload)
    result["metrics"] = [row, row]
    with pytest.raises(ValidationError, match="duplicate node/metric/precision"):
        Artifact.model_validate(payload)
    result["metrics"] = [row]
    payload["ir"]["nodes"][-1].update(support="unsupported", unsupported_reason="待展开")
    with pytest.raises(ValidationError, match="unsupported nodes prevent"):
        Artifact.model_validate(payload)
    result["completeness"] = "partial"
    Artifact.model_validate(payload)


def test_snapshot_pinned_and_paths(payload):
    # Synthetic hashes test syntax only, never published as a model source receipt.
    source = {
        "path": "config.json",
        "url": "https://example.invalid/config.json",
        "sha256": "a" * 64,
        "size_bytes": 1,
        "collected_at": "2026-11-30T00:00:00Z",
    }
    snapshot = {
        "provider": "fixture",
        "repository": "fixture/not-a-real-model",
        "requested_revision": "main",
        "commit": "a" * 40,
        "files": [source],
        "code_sources": [],
    }
    ModelSnapshot.model_validate(snapshot)
    for path in ["../config.json", "/config.json", "dir/../../x", "..\\x", "."]:
        with pytest.raises(ValidationError):
            SourceFile.model_validate({**source, "path": path})
    with pytest.raises(ValidationError):
        SourceFile.model_validate({**source, "collected_at": "2026-11-30T00:00:00"})
    with pytest.raises(ValidationError):
        ModelSnapshot.model_validate({**snapshot, "commit": "main"})
    with pytest.raises(ValidationError):
        ModelSnapshot.model_validate({**snapshot, "files": [source, source]})
    payload["purpose"] = "model_analysis"
    with pytest.raises(ValidationError, match="require a snapshot"):
        Artifact.model_validate(payload)
    payload["snapshot"] = snapshot
    Artifact.model_validate(payload)
    payload["purpose"] = "synthetic_contract_test"
    with pytest.raises(ValidationError, match="synthetic artifacts forbid"):
        Artifact.model_validate(payload)


def test_static_runtime_binding(payload):
    binding = {
        "node_ids": ["matmul"],
        "framework": "vllm",
        "version": "0.34.0",
        "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
        "status": "unresolved",
        "symbols": [],
        "primitives": [],
        "conditions": {"backend": {"value": None, "reason": "未配置"}},
        "reason": "仅测试契约，未核验运行时绑定",
        "evidence": payload["scenario"]["evidence"],
    }
    RuntimeBinding.model_validate(binding)
    payload["runtime_bindings"] = [binding]
    Artifact.model_validate(payload)
    binding["node_ids"] = ["missing"]
    with pytest.raises(ValidationError, match="missing node"):
        Artifact.model_validate(payload)
    binding["version"] = "main"
    with pytest.raises(ValidationError):
        RuntimeBinding.model_validate(binding)


def test_empty_catalog_has_no_invented_devices():
    catalog = empty_catalog()
    assert catalog.records == []
    advice = recommend(catalog)
    assert advice.status == "unavailable"
    assert advice.catalog_version == catalog.version
    assert advice.reason
    with pytest.raises(ValidationError):
        DeviceCatalog.model_validate({"version": "fixture", "records": [{"id": "fake"}]})


def test_schema_is_draft_and_serializable():
    schema = Artifact.model_json_schema()
    assert schema["properties"]["contract_status"]["const"] == "draft"
    assert schema["properties"]["schema_version"]["const"] == "0.1.0-draft.1"
    assert schema["additionalProperties"] is False
    json.dumps(schema, allow_nan=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "1.0.0"),
        ("contract_status", "stable"),
        ("semantic_coverage", "complete"),
        ("unknown_field", 0),
    ],
)
def test_no_silent_upgrade_or_completeness_claim(payload, field, value):
    payload[field] = value
    with pytest.raises(ValidationError):
        Artifact.model_validate(payload)
