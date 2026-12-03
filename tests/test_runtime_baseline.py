"""Accepted-profile validation and independent KDA boundary payload tests."""

import csv
import hashlib
import io
import json
from dataclasses import FrozenInstanceError

import pytest
from test_checkpoint import PREFIX, install
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture

from model2hardware import snapshots
from model2hardware.cli import json_text, write_output
from model2hardware.contracts import KnownText, Shape
from model2hardware.runtime_baseline import (
    DEFAULT_PROFILE,
    PROFILE_ID,
    audit_kimi3_baseline,
    load_runtime_baseline,
)
from scripts.audit_kimi3_baseline import audit_csv

tiny_sources = _tiny_sources_fixture


@pytest.fixture
def baseline_sources(tiny_sources, monkeypatch):
    root, manifest, paths, _, _ = tiny_sources
    receipt = json.loads(manifest.read_bytes())
    for name in snapshots.BASELINE_RUNTIME_FILES:
        raw = b'raise RuntimeError("audit must not execute this synthetic upstream code")\n'
        path = root / "runtimes" / "vllm" / snapshots.RUNTIME_COMMIT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        logical = "runtime/" + name
        paths[logical] = path
        receipt["files"].append(
            {
                "path": logical,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "url": "https://example.invalid/synthetic/" + name,
            }
        )
    raw = json.dumps(receipt).encode()
    manifest.write_bytes(raw)
    monkeypatch.setattr(snapshots, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    return tiny_sources


def audit(artifact, fixture):
    return audit_kimi3_baseline(artifact, sources_root=fixture[0], manifest_path=fixture[1])


def test_approved_profile_explicit_states_identity_and_immutable_copy():
    profile = load_runtime_baseline()
    payload = profile.as_dict()
    assert payload["profile_id"] == PROFILE_ID
    settings = payload["settings"]
    assert settings["mamba_cache_dtype"] == "bfloat16"
    assert settings["mamba_ssm_cache_dtype"] == "float32"
    assert settings["kda_spec_decode_backend"] == "native"
    assert settings["mla_attention_backend"] is None
    assert profile.sha256 == hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest()
    settings["mamba_cache_dtype"] = "wrong"
    assert profile.as_dict()["settings"]["mamba_cache_dtype"] == "bfloat16"
    with pytest.raises(FrozenInstanceError):
        profile.sha256 = "wrong"


@pytest.mark.parametrize(
    "key,value",
    [
        ("tensor_parallel_size", True),
        ("tensor_parallel_size", 1.0),
        ("tensor_parallel_size", "1"),
        ("tensor_parallel_size", 2),
        ("enable_expert_parallel", True),
        ("enable_expert_parallel", 0),
        ("decode_backend", "native"),
        ("kda_decode_backend", "auto"),
        ("kda_spec_decode_backend", "triton"),
        ("kda_spec_decode_backend", "flashinfer"),
        ("mamba_cache_dtype", "auto"),
        ("mamba_ssm_cache_dtype", "bfloat16"),
        ("VLLM_SSM_CONV_STATE_LAYOUT", "DS"),
        ("enable_prefix_caching", True),
        ("speculative_config", {}),
        ("num_spec", 1),
        ("use_replayssm", True),
        ("mla_attention_backend", "TRITON_MLA"),
        ("moe_backend", "triton"),
        ("state_pool_slots", 1),
        ("state_index_dtype", "int64"),
    ],
)
def test_unapproved_or_mistyped_profile_setting_rejected(tmp_path, key, value):
    payload = load_runtime_baseline().as_dict()
    payload["settings"][key] = value
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="approved"):
        load_runtime_baseline(path)


@pytest.mark.parametrize("change", ["missing", "extra", "top_extra", "wrong_id", "wrong_commit"])
def test_profile_requires_exact_versioned_fields(tmp_path, change):
    payload = load_runtime_baseline().as_dict()
    if change == "missing":
        del payload["settings"]["model_dtype"]
    elif change == "extra":
        payload["settings"]["kda_state_dtype"] = "bfloat16"
    elif change == "top_extra":
        payload["silent_defaults"] = True
    elif change == "wrong_id":
        payload["profile_id"] = "future.v2"
    else:
        payload["runtime_commit"] = "0" * 40
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_runtime_baseline(path)


@pytest.mark.parametrize("raw", [b'{"settings":{},"settings":{}}', b" " * (16 * 1024 + 1)])
def test_profile_duplicate_keys_and_oversize_rejected(tmp_path, raw):
    path = tmp_path / "profile.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_runtime_baseline(path)


def test_profile_serialization_roundtrip(tmp_path):
    path = tmp_path / "profile.json"
    profile = load_runtime_baseline()
    path.write_text(json_text(profile.as_dict()))
    restored = load_runtime_baseline(path)
    assert restored.as_dict() == profile.as_dict()
    assert restored.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_active_state_payload_aliases_copies_and_unknowns(baseline_sources):
    artifact = build(baseline_sources)
    before = artifact.model_dump(mode="json")
    report = audit(artifact, baseline_sources)
    summary = report["summary"]
    # Each of nine KDA layers: 3*2*4*3 BF16 elements + 2*4*4 FP32 elements.
    assert summary["active_state_payload_bytes"] == 9 * (144 + 128)
    assert summary["active_state_storage_count"] == 18
    assert len(report["states"]) == 18  # Not 36 for before + after.
    assert [s["per_active_slot_shape"] for s in report["states"][:2]] == [[3, 24], [2, 4, 4]]
    assert summary["allocated_state_pool_bytes"] is None
    assert summary["temporary_peak_bytes"] is None
    assert summary["optional_copies_not_allocated"] == 18
    assert all(not c["allocated"] and c["payload_bytes"] == 0 for c in report["optional_copies"])
    # Empty checkpoint: parameter reads remain unknown, not inferred from config dimensions.
    assert summary["recurrence_read"]["known_subtotal"] == 9 * 128
    assert summary["recurrence_write"]["known_subtotal"] == 9 * 128
    assert summary["recurrence_read"]["value"] is None
    assert summary["recurrence_write"]["value"] is None
    assert len(report["runtime_source_files"]) == 11
    assert len(report["input_snapshot"]["code_sources"][0]["files"]) == 8
    assert report["product_metrics_modified"] is False
    assert report["complete_runtime_analysis"] is False
    assert set(report["open_technical_questions"]) == {f"Q{i:02d}" for i in range(1, 6)}
    for boundary in report["recurrence_boundaries"]:
        assert boundary["selected"] is True
        assert boundary["applied_to_product_metrics"] is False
        assert [a["buffer"] for a in boundary["writes"]].count("state") == 1
        assert "outer" in boundary["non_materialized"]
        index = next(a for a in boundary["reads"] if a["buffer"] == "state_index")
        assert index["bytes"] is None and "int64" in index["reason"]
        assert boundary["writes"][0]["bytes"] is None  # No blanket BF16 output inference.
    assert artifact.model_dump(mode="json") == before
    assert artifact.scenario.formats_and_conditions["kda_state_dtype"].value is None
    assert all(s.capacity.value is None for s in artifact.ir.storages if ".runtime." in s.id)
    assert artifact.runtime_bindings == []


def test_parameter_headers_count_once_and_ignore_editable_artifact_values(
    baseline_sources, monkeypatch
):
    install(
        baseline_sources,
        monkeypatch,
        [
            (PREFIX + "self_attn.A_log", [3], "F32", 12),
            (PREFIX + "self_attn.dt_bias", [8], "F32", 32),
        ],
    )
    artifact = build(baseline_sources)
    state = next(
        t for t in artifact.ir.tensors if t.id.endswith("layer.000.attention.recurrent.before")
    )
    # An erroneous artifact capacity must not become the formula's source of truth.
    storage = next(s for s in artifact.ir.storages if s.id == state.storage_id)
    storage.capacity.known_subtotal = 999999
    report = audit(artifact, baseline_sources)
    reads = report["recurrence_boundaries"][0]["reads"]
    assert next(a for a in reads if a["buffer"] == "A_log")["bytes"] == 8  # Not source 12 B.
    assert next(a for a in reads if a["buffer"] == "dt_bias")["bytes"] == 32
    assert report["summary"]["recurrence_read"]["known_subtotal"] == 9 * 128 + 8 + 32
    assert report["summary"]["recurrence_write"]["known_subtotal"] == 9 * 128
    assert storage.capacity.known_subtotal == 999999  # Audit did not "repair" the input.


@pytest.mark.parametrize("kind", ["shape", "alias", "category", "module", "copy", "scenario"])
def test_inconsistent_input_rejected(baseline_sources, kind):
    artifact = build(baseline_sources)
    state = next(
        t for t in artifact.ir.tensors if t.id.endswith("layer.000.attention.recurrent.before")
    )
    if kind == "shape":
        state.shape = Shape(value=[1, 2, 2, 8], reason=None)  # Same bytes, wrong axes.
    elif kind == "alias":
        state.storage_id = next(s.id for s in artifact.ir.storages if s.category == "weight")
    elif kind == "category":
        next(s for s in artifact.ir.storages if s.id == state.storage_id).category = "activation"
    elif kind == "module":
        artifact.ir.nodes = [
            n for n in artifact.ir.nodes if not n.id.endswith("layer.000.attention")
        ]
    elif kind == "copy":
        artifact.ir.storages = [s for s in artifact.ir.storages if ".runtime." not in s.id]
    else:
        artifact.scenario.formats_and_conditions["kda_state_dtype"] = KnownText(
            value="BF16", reason=None
        )
    with pytest.raises(ValueError):
        audit(artifact, baseline_sources)


@pytest.mark.parametrize("name", snapshots.BASELINE_RUNTIME_FILES)
def test_additional_evidence_corruption_and_missing_rejected(baseline_sources, name):
    artifact = build(baseline_sources)
    path = baseline_sources[2]["runtime/" + name]
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="pinned evidence"):
        audit(artifact, baseline_sources)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        audit(artifact, baseline_sources)


def test_unlisted_baseline_evidence_rejected(tiny_sources):
    with pytest.raises(ValueError, match="baseline evidence"):
        snapshots.load_kimi3_runtime_baseline_evidence(tiny_sources[0], tiny_sources[1])


def test_audit_determinism_and_csv_json_roundtrip(baseline_sources, tmp_path):
    artifact = build(baseline_sources)
    report = audit(artifact, baseline_sources)
    assert report == audit(artifact, baseline_sources)
    table = list(csv.DictReader(io.StringIO(audit_csv(report))))
    assert len(table) == 9 * 5
    for key in ("states", "optional_copies", "recurrence_boundaries"):
        assert [json.loads(r["details_json"]) for r in table if r["record_kind"] == key] == report[
            key
        ]
    assert all(row["profile_sha256"] == report["profile_sha256"] for row in table)
    path = tmp_path / "report.json"
    write_output(path, json_text(report))
    write_output(path, json_text(report))
    assert json.loads(path.read_text()) == report
    with pytest.raises(OSError, match="refusing to replace"):
        write_output(path, "different\n")
