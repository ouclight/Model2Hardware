"""C6 independent boundary arithmetic and conservative source/IR binding tests."""

import csv
import io
import json
import sys

import pytest
from test_checkpoint import PREFIX, install
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_runtime_baseline import baseline_sources as _baseline_sources_fixture
from test_runtime_integration import selected_build

from model2hardware import snapshots
from model2hardware.cli import json_text
from model2hardware.contracts import KnownText
from model2hardware.kda_convolution import audit_kimi3_convolution, convolution_boundary
from scripts.audit_kimi3_convolution import audit_csv, main

tiny_sources = _tiny_sources_fixture
baseline_sources = _baseline_sources_fixture


def audit(artifact, fixture):
    return audit_kimi3_convolution(artifact, sources_root=fixture[0], manifest_path=fixture[1])


def conv_entries(parts="qkv", *, shape=(8, 1, 4), dtype="F32", nbytes=128):
    return [(PREFIX + f"self_attn.{p}_conv1d.weight", list(shape), dtype, nbytes) for p in parts]


@pytest.mark.parametrize("width", range(2, 8))
def test_independent_channel_history_weight_enumeration(width):
    # H=2, D=4; enumerate unique boundary elements, not implementation formula reuse.
    current = [(q, h, d) for q in range(3) for h in range(2) for d in range(4)]
    history = [(channel, t) for channel in current for t in range(width - 1)]
    weights = [(channel, t) for channel in current for t in range(width)]
    report = convolution_boundary(2, 4, width, weight_verified=True)
    reads = {a["buffer"]: a for a in report["reads"]}
    writes = {a["buffer"]: a for a in report["writes"]}
    assert reads["kernel_input_after_cast"]["bytes"] == len(current) * 2
    assert reads["conv_history"]["bytes"] == writes["conv_history"]["bytes"] == len(history) * 2
    assert reads["conv_weight"]["bytes"] == len(weights) * 4
    assert report["read_total"]["known_subtotal"] == sum(
        [2] * len(current) + [2] * len(history) + [4] * len(weights)
    )
    assert report["write_total"]["known_subtotal"] == len(history) * 2
    assert report["read_total"]["value"] is None
    assert report["write_total"]["value"] is None
    assert reads["state_index"]["elements"] == 1 and reads["state_index"]["bytes"] is None
    assert writes["packed_conv_out"]["storage_dtype"] is None
    assert "history_shift" in report["internal_logical_steps"]
    # No separate window/product/sigmoid buffers or repeated weights/index loads are charged.
    assert len(reads) == 4 and len(writes) == 2


@pytest.mark.parametrize(
    "args", [(True, 4, 4), (2, 4.0, 4), (2, 4, True), (0, 4, 4), (2, -1, 4), (2, 4, 1), (2, 4, 8)]
)
def test_invalid_dimensions_rejected(args):
    with pytest.raises(ValueError, match="dimensions"):
        convolution_boundary(*args)


def test_verification_flag_must_be_boolean():
    with pytest.raises(ValueError, match="evidence"):
        convolution_boundary(2, 4, 4, weight_verified=1)


def test_readonly_selected_profile_unknowns_and_csv_roundtrip(baseline_sources):
    artifact = selected_build(baseline_sources)
    before = artifact.model_dump_json()
    report = audit(artifact, baseline_sources)
    summary = report["summary"]
    assert summary["kda_layers"] == 9
    assert summary["convolution_read"] == {
        "value": None,
        "known_subtotal": 9 * (48 + 144),
        "unknown_buffers": ["conv_weight", "state_index"],
    }
    assert summary["convolution_write"] == {
        "value": None,
        "known_subtotal": 9 * 144,
        "unknown_buffers": ["packed_conv_out"],
    }
    assert summary["conv_weight_read_known_bytes"] == 0
    assert summary["non_weight_read_known_bytes"] == 1728
    assert summary["allocated_state_pool_bytes"] is summary["temporary_peak_bytes"] is None
    assert report["product_metrics_modified"] is report["complete_runtime_analysis"] is False
    material = report["materialization"]
    assert material["input_conversion"]["allocated"] is None
    assert material["input_conversion"]["logical_write_bytes"] is None
    assert material["packed_output"]["allocated"] is True
    assert material["packed_output"]["storage_dtype_relation"] == "same_as_original_projection"
    assert material["packed_output"]["payload_bytes"] is None
    assert material["state_update"]["additional_state_allocation"] is False
    assert material["internal_steps"]["independent_buffers"] is False
    assert all(b["applied_to_product_metrics"] is False for b in report["convolution_boundaries"])
    assert len(report["input_snapshot"]["code_sources"][0]["files"]) == 11
    for proof in report["evidence"].values():
        assert len(proof["source_file"]["sha256"]) == 64
        assert proof["source_file"]["url"].startswith("https://example.invalid/")
    rows = list(csv.DictReader(io.StringIO(audit_csv(report))))
    assert len(rows) == 10
    assert rows[0]["record_kind"] == "audit_context"
    restored = json.loads(rows[0]["details_json"])
    restored["convolution_boundaries"] = [json.loads(r["details_json"]) for r in rows[1:]]
    assert restored == report
    assert json_text(audit(artifact, baseline_sources)) == json_text(report)
    assert audit_csv(audit(artifact, baseline_sources)) == audit_csv(report)
    assert artifact.model_dump_json() == before


@pytest.mark.parametrize("parts,expected", [("qkv", 384), ("qk", 0), ("", 0)])
def test_headers_required_not_artifact_capacity(baseline_sources, monkeypatch, parts, expected):
    install(baseline_sources, monkeypatch, conv_entries(parts))
    artifact = selected_build(baseline_sources)
    weight = next(
        t for t in artifact.ir.tensors if t.id.endswith("layer.000.attention.convolution.weight")
    )
    storage = next(s for s in artifact.ir.storages if s.id == weight.storage_id)
    storage.capacity.value = 999999  # Editable input is not trusted or repaired by the audit.
    before = artifact.model_dump_json()
    report = audit(artifact, baseline_sources)
    assert report["summary"]["convolution_read"]["known_subtotal"] == 1728 + expected
    assert report["summary"]["conv_weight_read_known_bytes"] == expected
    assert report["summary"]["non_weight_read_known_bytes"] == 1728
    first = report["convolution_boundaries"][0]
    assert len(first["checkpoint_parameters"]) == 3
    assert sum(h["verified"] for h in first["checkpoint_parameters"]) == len(parts)
    if parts == "qkv":
        assert first["read_total"]["known_subtotal"] == 576
        assert all(h["source_file"]["sha256"] for h in first["checkpoint_parameters"])
    assert artifact.model_dump_json() == before


@pytest.mark.parametrize("dtype,shape,nbytes", [("BF16", (8, 1, 4), 64), ("F32", (8, 4), 128)])
def test_conflicting_header_evidence_rejected(baseline_sources, monkeypatch, dtype, shape, nbytes):
    artifact = selected_build(baseline_sources)
    install(baseline_sources, monkeypatch, conv_entries(dtype=dtype, shape=shape, nbytes=nbytes))
    # Rebind only the receipt for this deliberately inconsistent fixture. Never write real sources.
    source = snapshots.load_kimi3_sources(baseline_sources[0], baseline_sources[1])
    source.snapshot.code_sources[0].files.extend(
        snapshots.load_kimi3_runtime_baseline_evidence(baseline_sources[0], baseline_sources[1])
    )
    artifact.snapshot = source.snapshot
    with pytest.raises(ValueError, match="parameter header"):
        audit(artifact, baseline_sources)


@pytest.mark.parametrize(
    "change",
    [
        "shape",
        "alias",
        "category",
        "dtype",
        "stored_shape",
        "writer",
        "operator",
        "module",
        "cast_shape",
        "duplicate",
        "wiring",
    ],
)
def test_wrong_targets_rejected(baseline_sources, change):
    artifact = selected_build(baseline_sources)
    tensors = {t.id: t for t in artifact.ir.tensors}
    nodes = {n.id: n for n in artifact.ir.nodes}
    attn = artifact.scenario.id + ".decode.layer.000.attention"
    before = tensors[attn + ".conv_history.before"]
    if change == "shape":
        before.shape.value = [1, 3, 2, 4, 4]
    elif change == "alias":
        tensors[attn + ".conv_history_write.out"].storage_id = tensors[
            attn + ".recurrent.before"
        ].storage_id
    elif change == "category":
        next(s for s in artifact.ir.storages if s.id == before.storage_id).category = "weight"
    elif change == "dtype":
        before.storage_dtype = KnownText(value="FP32", reason=None)
    elif change == "stored_shape":
        before.stored_shape.value = [24, 3]
    elif change == "writer":
        nodes[attn + ".conv_history_write"].parent_id = attn + ".convolution"
    elif change == "operator":
        nodes[attn + ".convolution.input_cast"].operator = "identity"
    elif change == "module":
        artifact.ir.nodes.remove(nodes[attn + ".convolution"])
    elif change == "cast_shape":
        tensors[attn + ".convolution.input_cast.out"].shape.value = [1, 1, 2, 4]
    elif change == "wiring":
        tensors[attn + ".convolution.weight"].consumers.remove(attn + ".convolution.product")
    else:
        artifact.ir.tensors.append(before)
    with pytest.raises(ValueError):
        audit(artifact, baseline_sources)


@pytest.mark.parametrize("which", [snapshots.RUNTIME_CONV, snapshots.RUNTIME_KDA])
def test_corrupt_sources_rejected(baseline_sources, which):
    artifact = selected_build(baseline_sources)
    baseline_sources[2]["runtime/" + which].write_bytes(b"not the pinned source")
    with pytest.raises(ValueError, match="hash/size"):
        audit(artifact, baseline_sources)


def test_legacy_plan_not_silently_promoted(baseline_sources):
    with pytest.raises(ValueError, match="explicit KDA product plan"):
        audit(build(baseline_sources), baseline_sources)


def test_editable_activation_format_not_used_as_producer_evidence(baseline_sources):
    artifact = selected_build(baseline_sources)
    for tensor in artifact.ir.tensors:
        if tensor.id.endswith(
            (".q_proj.out", ".k_proj.out", ".v_proj.out", ".convolution.silu.out")
        ):
            tensor.storage_dtype = KnownText(value="BF16", reason=None)
    report = audit(artifact, baseline_sources)
    assert report["summary"]["convolution_write"]["unknown_buffers"] == ["packed_conv_out"]
    assert report["materialization"]["input_conversion"]["allocated"] is None


@pytest.mark.parametrize("change", ["snapshot", "scenario", "profile_hash"])
def test_inventory_and_conditions_rechecked(baseline_sources, change):
    artifact = selected_build(baseline_sources)
    if change == "snapshot":
        artifact.snapshot.code_sources[0].files.pop()
    else:
        key = "kda_conv_state_dtype" if change == "scenario" else "runtime_profile_sha256"
        artifact.scenario.formats_and_conditions[key] = KnownText(value="wrong", reason=None)
    with pytest.raises(ValueError):
        audit(artifact, baseline_sources)


def test_developer_entry_repeated_output_and_no_input_mutation(
    baseline_sources, tmp_path, monkeypatch, capsys
):
    artifact = selected_build(baseline_sources)
    input_path, out, table = (tmp_path / name for name in ("input.json", "audit.json", "audit.csv"))
    raw = json_text(artifact.model_dump(mode="json"))
    input_path.write_text(raw)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_kimi3_convolution.py",
            str(input_path),
            "--output",
            str(out),
            "--csv",
            str(table),
            "--sources-root",
            str(baseline_sources[0]),
            "--manifest",
            str(baseline_sources[1]),
        ],
    )
    main()
    report = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == report["summary"]
    main()  # Existing identical results are safe; no accumulating values.
    assert input_path.read_text() == raw
    assert out.read_text() == json_text(report)
    assert table.read_text() == audit_csv(report)
    out.write_text("unrelated content\n")
    with pytest.raises(OSError, match="refusing to replace"):
        main()
    assert out.read_text() == "unrelated content\n"
