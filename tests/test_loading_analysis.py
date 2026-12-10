"""C11 conditional normalization, parameter compatibility and immutable sources."""

import copy
import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_kda_producers import inventory as _inventory_fixture
from test_mlp_analysis import fixture_boundary

from model2hardware import kda_producer_sources as producers
from model2hardware import loading_analysis as analysis
from model2hardware import loading_sources as sources
from model2hardware.cli import json_text, write_output
from model2hardware.mlp_analysis import layer_boundaries
from scripts.audit_kimi3_loading import audit_csv

inventory = _inventory_fixture


def inputs():
    config, ck, calls = fixture_boundary()
    config["quantization_config"]["format"] = "mxfp4-pack-quantized"
    return config["quantization_config"], layer_boundaries(config, ck, calls, "s.decode")


@pytest.mark.parametrize("user", [None, "mxfp4", "compressed-tensors"])
def test_normalization_before_resolution_without_mutation(user):
    quant, _ = inputs()
    before = copy.deepcopy(quant)
    case = analysis.normalize_case(quant, "KimiK3ForConditionalGeneration", user_quant=user)
    assert quant == before
    assert case["normalized_config"] == {**quant, "quant_method": "mxfp4"}
    assert case["hook_applies"]
    assert case["backend_selected"] is None
    conflict = user == "compressed-tensors"
    assert case["status"] == ("configuration_conflict" if conflict else "conditional_verified")
    assert case["effective_method_under_conditions"] == (None if conflict else "mxfp4")


@pytest.mark.parametrize("change", ["architecture", "format", "method", "extra"])
def test_outside_reviewed_conditions_do_not_select_linear(change):
    quant, _ = inputs()
    architecture = "OtherModel" if change == "architecture" else "KimiK3ForConditionalGeneration"
    if change == "format":
        quant.pop("format")  # A group's format alone does not trigger the hook.
    elif change == "method":
        quant["quant_method"] = "other"
    case = analysis.normalize_case(quant, architecture, extra_overrides=change == "extra")
    assert case["effective_method_under_conditions"] is None
    assert case["linear_method_under_conditions"] is None


def test_mtp_registration_does_not_claim_decode_support():
    quant, _ = inputs()
    assert analysis.normalize_case(quant, "KimiK3MTPModel")["hook_applies"]


def test_trace_readonly_and_no_output_inference(tmp_path):
    quant, layers = inputs()
    before = copy.deepcopy(layers)
    case = analysis.normalize_case(quant, "KimiK3ForConditionalGeneration")
    rows = analysis.trace_layers(layers, case)
    assert layers == before
    projections = [p for row in rows for p in row["projections"]]
    assert len(projections) == 4
    assert all(p["c10_gap_explained_by_normalization"] for p in projections)
    assert all(p["parameter_dtype_under_conditions"] == "BF16" for p in projections)
    assert all(p["runtime_output_dtype"] is None for p in projections)
    assert all(row["moe_output_dtype"] is None for row in rows)
    report = {"case": case, "layers": rows}
    records = list(csv.DictReader(io.StringIO(audit_csv(report))))
    restored = json.loads(records[0]["details_json"])
    restored["layers"] = [json.loads(r["details_json"]) for r in records[1:]]
    assert restored == report
    target = tmp_path / "report.json"
    write_output(target, json_text(report))
    write_output(target, json_text(restored))
    with pytest.raises(OSError):
        write_output(target, "different")


@pytest.mark.parametrize("change", ["dtype", "source", "packed", "scale", "case"])
def test_unknown_or_changed_header_not_promoted(change):
    quant, layers = inputs()
    p = layers[1]["routed_projections"][0]
    if change in {"dtype", "source"}:
        p["checkpoint"][change] = None
    elif change in {"packed", "scale"}:
        p[change + "_present"] = True
    case = analysis.normalize_case(
        quant, "KimiK3ForConditionalGeneration", extra_overrides=change == "case"
    )
    result = analysis.trace_layers(layers, case)[1]["projections"][0]
    assert not result["load_name_shape_dtype_compatible"]
    assert result["parameter_dtype_under_conditions"] is None
    assert result["checkpoint_to_mxfp4_conversion_required"] is None


@pytest.mark.parametrize("change", ["duplicate", "name"])
def test_binding_fails_closed(change):
    quant, layers = inputs()
    if change == "duplicate":
        layers.append(layers[1])
    else:
        layers[1]["routed_projections"][0]["checkpoint"]["name"] = "wrong.weight"
    with pytest.raises(ValueError, match="binding"):
        analysis.trace_layers(
            layers, analysis.normalize_case(quant, "KimiK3ForConditionalGeneration")
        )


@pytest.fixture
def c11_inventory(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "c11.json"
    sources.run(root, receipt, fetch=True)
    return root, runtime, receipt, data


def test_source_restore_and_repeat(c11_inventory, monkeypatch):
    root, runtime, receipt, data = c11_inventory
    before = receipt.read_bytes()
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert target.read_bytes() == data[1] and receipt.read_bytes() == before


@pytest.mark.parametrize("change", ["source", "symlink", "commit", "hash", "large", "duplicate"])
def test_source_fails_closed(c11_inventory, change):
    root, runtime, receipt, _ = c11_inventory
    target = runtime / "vllm/example.py"
    if change == "source":
        target.write_bytes(b"changed")
    elif change == "symlink":
        target.unlink()
        target.symlink_to(runtime / "LICENSE")
    elif change == "large":
        receipt.write_bytes(b" " * (128 * 1024 + 1))
    elif change == "duplicate":
        receipt.write_text('{"files":[],"files":[]}')
    else:
        doc = json.loads(receipt.read_bytes())
        if change == "commit":
            doc["commit"] = "main"
        else:
            doc["files"][0]["sha256"] = "0" * 64
        receipt.write_text(json_text(doc))
    before = receipt.read_bytes()
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == before


def test_fixed_sources_hash_license_and_evidence_ranges():
    receipt = json.loads(sources.RECEIPT.read_bytes())
    assert [r["path"] for r in receipt["files"]] == list(sources.FILES)
    assert len(sources.FILES) == 6
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for r in receipt["files"]:
        raw = (root / r["path"]).read_bytes()
        assert len(raw) == r["bytes"]
        assert hashlib.sha256(raw).hexdigest() == r["sha256"]
        assert (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == r["git_blob_sha1"]
        )
        assert r["path"] == "LICENSE" or b"SPDX-License-Identifier: Apache-2.0" in raw[:256]
    for _, name, first, last, _ in analysis.PROOFS:
        assert 1 <= first <= last <= len((root / name).read_bytes().splitlines())


@pytest.mark.parametrize("change", [None, "architecture", "format"])
def test_audit_orchestration_readonly(monkeypatch, change):
    quant, layers = inputs()
    config = {
        "architectures": ["KimiK3ForConditionalGeneration"],
        "text_config": {"quantization_config": quant},
    }
    if change == "architecture":
        config["architectures"] = ["OtherModel"]
    elif change == "format":
        quant.pop("format")
    base = {
        "layers": layers,
        "evidence": {},
        "profile": "synthetic",
        "profile_sha256": "a" * 64,
        "input_snapshot": {},
        "conditions": [],
        "summary": {"unresolved_mlp_outputs": 2, "attnres_conditional_dtype_calls": 5},
    }
    before = copy.deepcopy(base)
    monkeypatch.setattr(analysis, "audit_mlp", lambda *a, **kw: base)
    for name in ["run", "verify_producer_sources", "verify_attnres_sources"]:
        monkeypatch.setattr(analysis, name, lambda *a, **kw: {"files": []})
    monkeypatch.setattr(
        analysis,
        "_manifest_records",
        lambda *a: ({}, {"model/config.json": {"sha256": "b" * 64, "bytes": 9999}}),
    )
    monkeypatch.setattr(analysis, "_read_verified", lambda *a: json_text(config).encode())
    monkeypatch.setattr(analysis, "PROOFS", ())
    artifact = SimpleNamespace(marker="unchanged")
    if change:
        with pytest.raises(ValueError):
            analysis.audit_loading(artifact)
    else:
        report = analysis.audit_loading(artifact)
        assert report["summary"]["c10_gaps_explained"] == 4
        assert report["summary"]["unresolved_moe_outputs"] == 2
        assert report["summary"]["attnres_conditional_dtype_calls"] == 5
        assert report["explicit_compressed_tensors_case"]["status"] == "configuration_conflict"
        assert not report["runtime_execution_verified"] and not report["product_metrics_modified"]
        assert report == analysis.audit_loading(artifact)
    assert base == before and artifact == SimpleNamespace(marker="unchanged")
