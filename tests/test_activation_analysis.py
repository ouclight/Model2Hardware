"""Conditional storage transfer and source integrity; no upstream code execution."""

import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_kda_producers import inventory as _inventory_fixture
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_runtime_baseline import baseline_sources as _baseline_sources_fixture
from test_runtime_integration import selected_build

from model2hardware import activation_analysis as analysis
from model2hardware import activation_sources as sources
from model2hardware import kda_producer_sources as producers
from model2hardware.cli import json_text, write_output
from model2hardware.snapshots import RUNTIME_MODEL, load_kimi3_sources
from scripts.audit_kimi3_activations import audit_csv

inventory = _inventory_fixture
tiny_sources = _tiny_sources_fixture
baseline_sources = _baseline_sources_fixture


@pytest.mark.parametrize("interval,count", [(1, 5), (3, 10), (12, 93)])
def test_cross_layer_unknown_delta_does_not_invent_unknown_prefix(interval, count):
    # Independent schedule: keep reset layers KDA, allow MLA between resets.
    kinds = ["KDA" if i % interval == 0 or i % 4 != 3 else "MLA" for i in range(count)]
    rows = analysis.trace_prefix(kinds, interval, seed_dtype="BF16", linear_preserves=True)
    assert [r["layer_index"] for r in rows if r["prefix_reset"]] == list(range(0, count, interval))
    for row, kind in zip(rows, kinds, strict=True):
        assert row["attention_input_dtype"] == row["prefix_after_dtype"] == "BF16"
        assert row["mlp_output_dtype"] is None
        if kind == "MLA":
            assert row["attention_output_dtype"] is row["kda_boundary"] is None
        else:
            assert row["attention_output_dtype"] == "BF16"
            assert row["kda_boundary"]["input_cast_allocated"] is False
    if count == 93:
        assert [r["layer_index"] for r in rows if r["prefix_reset"]] == [
            0,
            12,
            24,
            36,
            48,
            60,
            72,
            84,
        ]
        assert sum(k == "KDA" for k in kinds) == 70  # Synthetic schedule, not model fixture.


def test_unknown_reset_poisoning_is_not_silently_repaired():
    rows = analysis.trace_prefix(
        ["KDA", "MLA", "MLA", "KDA", "KDA"], 2, seed_dtype="BF16", linear_preserves=True
    )
    assert [r["attention_input_dtype"] for r in rows] == ["BF16"] * 3 + [None] * 2
    assert [r["prefix_after_dtype"] for r in rows] == ["BF16"] * 2 + [None] * 3
    assert rows[-1]["kda_boundary"]["input_cast_allocated"] is None
    assert rows[-1]["block_storage_dtype"] == "BF16"  # Original allocation is not recreated.


@pytest.mark.parametrize("preserves", [None, False])
def test_online_override_unknown_does_not_infer_output(preserves):
    rows = analysis.trace_prefix(["KDA"] * 3, 2, seed_dtype="BF16", linear_preserves=preserves)
    assert rows[0]["attention_input_dtype"] == "BF16"
    assert all(r["attention_output_dtype"] is None for r in rows)
    assert rows[0]["kda_boundary"]["qkv_projection_dtype"] is None
    assert all(r["prefix_after_dtype"] is None for r in rows)


def test_external_embedding_unknown_blocks_seed():
    rows = analysis.trace_prefix(["KDA", "MLA", "KDA"], 2, seed_dtype=None, linear_preserves=True)
    assert all(r["attention_input_dtype"] is None for r in rows)
    assert all(r["block_storage_dtype"] is None for r in rows)


@pytest.mark.parametrize(
    "kinds,block,seed,preserves",
    [
        ([], 12, "BF16", True),
        (["OTHER"], 12, "BF16", True),
        (["KDA"], True, "BF16", True),
        (["KDA"], 0, "BF16", True),
        (["KDA"], 1.5, "BF16", True),
        (["KDA"], 12, "FP32", True),
        (["KDA"], 12, "BF16", 1),
    ],
)
def test_unsupported_trace_input(kinds, block, seed, preserves):
    with pytest.raises(ValueError):
        analysis.trace_prefix(kinds, block, seed_dtype=seed, linear_preserves=preserves)


@pytest.fixture
def c8_inventory(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "c8.json"
    sources.run(root, receipt, fetch=True)
    return root, runtime, receipt, data


def test_c8_restore_repeat_and_missing(c8_inventory, monkeypatch):
    root, runtime, receipt, data = c8_inventory
    before = receipt.read_bytes()
    sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == before
    path = runtime / "vllm/example.py"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert path.read_bytes() == data[1] and receipt.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    ["source", "tree", "symlink", "duplicate", "large", "commit", "path", "hash", "float_bytes"],
)
def test_c8_source_and_receipt_fail_closed(c8_inventory, change):
    root, runtime, receipt, _ = c8_inventory
    target = runtime / "vllm/example.py"
    if change == "source":
        target.write_bytes(b"user content")
    elif change == "tree":
        (runtime / "metadata/git-tree.json").write_bytes(b"{}")
    elif change == "symlink":
        target.unlink()
        target.symlink_to(runtime / "LICENSE")
    elif change == "duplicate":
        receipt.write_text('{"files":[],"files":[]}')
    elif change == "large":
        receipt.write_bytes(b" " * (128 * 1024 + 1))
    else:
        report = json.loads(receipt.read_bytes())
        if change == "commit":
            report["commit"] = "main"
        elif change == "path":
            report["files"][0]["path"] = "../escape"
        elif change == "hash":
            report["files"][0]["sha256"] = "0" * 64
        else:
            report["files"][0]["bytes"] = float(report["files"][0]["bytes"])
        receipt.write_text(json_text(report))
    before = receipt.read_bytes()
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == before
    if change == "source":
        assert target.read_bytes() == b"user content"


def test_readonly_audit_csv_and_conditional_status(baseline_sources, monkeypatch, tmp_path):
    artifact = selected_build(baseline_sources)
    before = artifact.model_dump_json()
    config = dict(load_kimi3_sources(baseline_sources[0], baseline_sources[1]).text_config)
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "ignore": ["re:.*self_attn.*"],
    }
    monkeypatch.setattr(analysis, "run", lambda *a, **kw: {"files": []})
    monkeypatch.setattr(analysis, "verify", lambda *a, **kw: {"files": []})
    monkeypatch.setattr(analysis, "PROOFS", (("fixture", RUNTIME_MODEL, 1, 1, "test-only"),))
    monkeypatch.setattr(
        analysis, "load_kimi3_sources", lambda *a: SimpleNamespace(text_config=config)
    )
    report = analysis.audit_activations(
        artifact, sources_root=baseline_sources[0], manifest_path=baseline_sources[1]
    )
    assert report["case_status"] == "conditional_proof_not_new_profile_selection"
    assert report["selected_backend"] is None
    assert not report["product_metrics_modified"] and not report["all_activation_dtypes_verified"]
    assert all(b["selected"] is False for b in report["linear_backends"])
    assert report["summary"]["all_reset_layers_are_kda"] is False
    assert report["layers"][-1]["prefix_after_dtype"] is None
    assert artifact.model_dump_json() == before
    missing_mla = artifact.model_copy(deep=True)
    missing_mla.ir.nodes = [
        n for n in missing_mla.ir.nodes if n.id != artifact.scenario.id + ".decode.layer.003"
    ]
    with pytest.raises(ValueError, match="layer group"):
        analysis.audit_activations(
            missing_mla, sources_root=baseline_sources[0], manifest_path=baseline_sources[1]
        )
    again = analysis.audit_activations(
        artifact, sources_root=baseline_sources[0], manifest_path=baseline_sources[1]
    )
    assert json_text(again) == json_text(report)
    rows = list(csv.DictReader(io.StringIO(audit_csv(report))))
    restored = json.loads(rows[0]["details_json"])
    restored["layers"] = [json.loads(r["details_json"]) for r in rows[1:]]
    assert restored == report
    path = tmp_path / "report.json"
    write_output(path, json_text(report))
    write_output(path, json_text(again))
    with pytest.raises(OSError, match="refusing"):
        write_output(path, "different")
    bad = artifact.model_copy(deep=True)
    bad.scenario.analysis_plan = "not_the_selected_plan"
    with pytest.raises(ValueError):
        analysis.audit_activations(
            bad, sources_root=baseline_sources[0], manifest_path=baseline_sources[1]
        )


def test_tracked_c8_bytes_and_evidence_locations():
    receipt = json.loads(sources.RECEIPT.read_bytes())
    assert [r["path"] for r in receipt["files"]] == list(sources.FILES)
    assert len(sources.FILES) == 11
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for row in receipt["files"]:
        content = (root / row["path"]).read_bytes()
        assert len(content) == row["bytes"]
        assert hashlib.sha256(content).hexdigest() == row["sha256"]
        blob = b"blob " + str(len(content)).encode() + b"\0" + content
        assert hashlib.sha1(blob).hexdigest() == row["git_blob_sha1"]
    for _, name, first, last, _ in analysis.PROOFS:
        assert 1 <= first <= last <= len((root / name).read_bytes().splitlines())
