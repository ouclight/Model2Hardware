"""Independent call enumeration, parameter contracts and immutable source evidence."""

import copy
import csv
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import attnres_analysis as analysis
from model2hardware import attnres_sources as sources
from model2hardware import kda_producer_sources as producers
from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.cli import json_text, write_output
from model2hardware.contracts import SourceFile
from scripts.audit_kimi3_attnres import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize("count,block", [(1, 1), (1, 12), (3, 2), (24, 12), (93, 12), (97, 12)])
def test_independent_schedule(count, block):
    calls = analysis.call_schedule(count, block)
    assert len(calls) == 2 * count + 1
    written = []
    for i in range(count):
        pre, post = calls[2 * i : 2 * i + 2]
        assert pre["num_blocks"] == len(written)
        if i % block == 0:
            assert pre["block_write_idx"] == len(written)
            written.append(i)
            assert post["delta_from"] is None
        else:
            assert pre["block_write_idx"] == -1
            assert post["delta_from"] == f"layer.{i:03d}.attention"
        assert post["num_blocks"] == len(written)
        assert pre["delta_from"] == (None if i == 0 else f"layer.{i - 1:03d}.mlp")
        assert post["block_write_idx"] == -1
    assert calls[-1]["num_blocks"] == len(written)
    assert calls[-1]["delta_from"] == f"layer.{count - 1:03d}.mlp"
    assert calls[-1]["site"] == "final_attnres"


@pytest.mark.parametrize(
    "count,block", [(0, 1), (1, 0), (-1, 12), (True, 12), (3, False), (3, 2.0)]
)
def test_bad_schedule(count, block):
    with pytest.raises(ValueError):
        analysis.call_schedule(count, block)


def fixture_parameters(count=3, h=8, block=2):
    header = SourceFile(
        path="headers/test.header",
        url="https://example.invalid/header",
        sha256="a" * 64,
        size_bytes=100,
        collected_at="2026-12-08T00:00:00Z",
    )
    entries = {}
    model = "language_model.model."
    for i in range(count):
        for name in [
            "self_attention_res_norm",
            "self_attention_res_proj",
            "input_layernorm",
            "mlp_res_norm",
            "mlp_res_proj",
            "post_attention_layernorm",
        ]:
            key = model + f"layers.{i}." + name + ".weight"
            shape = (1, h) if name.endswith("proj") else (h,)
            entries[key] = WeightEntry(key, shape, "BF16", 0, h * 2, header.path)
    for name in ["output_attn_res_norm", "output_attn_res_proj"]:
        key = model + name + ".weight"
        shape = (1, h) if name.endswith("proj") else (h,)
        entries[key] = WeightEntry(key, shape, "BF16", 0, h * 2, header.path)
    ck = Checkpoint(entries, {header.path: header}, sum(e.nbytes for e in entries.values()))
    layers = [
        {
            "layer_index": i,
            "attention_kind": "MLA" if i % block else "KDA",
            "prefix_before_dtype": "BF16",
            "prefix_after_dtype": "BF16",
            "attention_input_dtype": "BF16",
            "attention_output_dtype": None if i % block else "BF16",
            "block_storage_dtype": "BF16",
        }
        for i in range(count)
    ]
    config = {"num_hidden_layers": count, "attn_res_block_size": block, "hidden_size": h}
    return config, ck, layers


def test_parameter_calls_unknowns_final_and_lossless_csv(tmp_path):
    config, ck, layers = fixture_parameters()
    before = copy.deepcopy((config, ck, layers))
    calls = analysis.parameter_calls("synthetic.decode", config, ck, layers)
    assert [c["dtype_contract_status"] for c in calls] == [
        "conditional_verified",
        "conditional_verified",
        "unresolved",
        "conditional_verified",
        "unresolved",
        "conditional_verified",
        "unresolved",
    ]
    assert (
        calls[3]["arguments"]["delta"]["dtype"] == "BF16"
    )  # MLA boundary proof, not all internals.
    assert calls[2]["arguments"]["delta"]["dtype"] is None  # Dense output not assumed.
    assert calls[-1]["arguments"]["delta"]["dtype"] is None  # MoE output not assumed.
    assert not calls[-1]["output_norm_present"]
    assert "output_norm_weight" not in calls[-1]["weights"]
    assert sum(len(c["weights"]) for c in calls) == 20
    assert all(not c["native_selected"] and not c["native_static_shape_eligible"] for c in calls)
    assert (config, ck, layers) == before
    report = {"purpose": "synthetic", "calls": calls}
    rows = list(csv.DictReader(io.StringIO(audit_csv(report))))
    restored = json.loads(rows[0]["details_json"])
    restored["calls"] = [json.loads(r["details_json"]) for r in rows[1:]]
    assert report == restored
    assert calls == analysis.parameter_calls("synthetic.decode", config, ck, layers)
    path = tmp_path / "audit.json"
    write_output(path, json_text(report))
    write_output(path, json_text(restored))
    with pytest.raises(OSError):
        write_output(path, "different")


def test_native_shape_limit_is_not_dtype_or_device_approval():
    config, ck, layers = fixture_parameters(97, 7168, 12)
    calls = analysis.parameter_calls("synthetic.decode", config, ck, layers)
    assert calls[0]["native_static_shape_eligible"]
    assert not calls[-1]["native_static_shape_eligible"]  # Nine blocks.
    assert calls[2]["native_static_shape_eligible"]
    assert calls[2]["dtype_contract_status"] == "unresolved"
    assert not any(c["native_selected"] for c in calls)


@pytest.mark.parametrize("dtype", ["BF16", "F32", "F16"])
def test_checkpoint_dtype_is_not_runtime_allocation(dtype):
    _, ck, _ = fixture_parameters()
    key = next(iter(ck.entries))
    ck.entries[key] = replace(ck.entries[key], dtype=dtype)
    result = analysis.weight_contract(ck, key, (8,))
    assert result["checkpoint_dtype"] == dtype
    assert result["runtime_dtype_under_conditions"] == "BF16"


@pytest.mark.parametrize("bad", ["shape", "dtype", "header"])
def test_weight_contradictions_rejected(bad):
    _, ck, _ = fixture_parameters()
    key = next(iter(ck.entries))
    if bad == "shape":
        ck.entries[key] = replace(ck.entries[key], shape=(7,))
    elif bad == "dtype":
        ck.entries[key] = replace(ck.entries[key], dtype="U8")
    else:
        ck.files.clear()
    with pytest.raises(ValueError):
        analysis.weight_contract(ck, key, (8,))


def test_missing_weight_and_unknown_prefix_remain_unknown():
    config, ck, layers = fixture_parameters()
    ck.entries.pop("language_model.model.layers.0.self_attention_res_norm.weight")
    layers[1]["prefix_before_dtype"] = None
    calls = analysis.parameter_calls("synthetic.decode", config, ck, layers)
    assert "norm_weight" in calls[0]["unresolved_dtype_arguments"]
    assert "prefix" in calls[2]["unresolved_dtype_arguments"]
    assert calls[0]["weights"]["norm_weight"]["runtime_dtype_under_conditions"] is None
    with pytest.raises(ValueError):
        analysis.parameter_calls("synthetic.decode", config, ck, layers[::-1])


@pytest.fixture
def c9_inventory(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "c9.json"
    sources.run(root, receipt, fetch=True)
    return root, runtime, receipt, data


def test_source_restore_and_repeat(c9_inventory, monkeypatch):
    root, runtime, receipt, data = c9_inventory
    before = receipt.read_bytes()
    sources.run(root, receipt)
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert target.read_bytes() == data[1] and receipt.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    ["source", "tree", "symlink", "duplicate", "large", "commit", "path", "hash", "float_bytes"],
)
def test_source_fails_closed(c9_inventory, change):
    root, runtime, receipt, _ = c9_inventory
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
        doc = json.loads(receipt.read_bytes())
        if change == "commit":
            doc["commit"] = "main"
        elif change == "path":
            doc["files"][0]["path"] = "../escape"
        elif change == "hash":
            doc["files"][0]["sha256"] = "0" * 64
        else:
            doc["files"][0]["bytes"] = float(doc["files"][0]["bytes"])
        receipt.write_text(json_text(doc))
    before = receipt.read_bytes()
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == before
    if change == "source":
        assert target.read_bytes() == b"user content"


def test_tracked_source_hashes_and_evidence_lines():
    receipt = json.loads(sources.RECEIPT.read_bytes())
    assert [r["path"] for r in receipt["files"]] == list(sources.FILES)
    assert len(sources.FILES) == 4
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for row in receipt["files"]:
        raw = (root / row["path"]).read_bytes()
        assert len(raw) == row["bytes"]
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        assert (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == row["git_blob_sha1"]
        )
    for _, name, first, last, _ in analysis.PROOFS:
        assert 1 <= first <= last <= len((root / name).read_bytes().splitlines())


def test_audit_orchestration_is_readonly_and_rejects_missing_nodes(monkeypatch):
    config, ck, layers = fixture_parameters()
    config["q_lora_rank"] = 2
    base = {
        "layers": layers,
        "evidence": {},
        "c7_sources": {"files": []},
        "c8_sources": {"files": []},
        "profile": "synthetic",
        "profile_sha256": "a" * 64,
        "input_snapshot": {},
        "conditions": ["synthetic conditions"],
    }
    monkeypatch.setattr(analysis, "audit_activations", lambda *a, **kw: copy.deepcopy(base))
    monkeypatch.setattr(analysis, "run", lambda *a, **kw: {"files": []})
    monkeypatch.setattr(analysis, "PROOFS", ())
    monkeypatch.setattr(analysis, "_manifest_records", lambda *a: ({}, {}))
    monkeypatch.setattr(
        analysis,
        "load_kimi3_sources",
        lambda *a: SimpleNamespace(text_config=config, checkpoint=ck),
    )
    ids = [c["node_id"] for c in analysis.parameter_calls("s.decode", config, ck, layers)]
    artifact = SimpleNamespace(
        scenario=SimpleNamespace(id="s"),
        ir=SimpleNamespace(nodes=[SimpleNamespace(id=i) for i in ids]),
    )
    before = copy.deepcopy(artifact)
    result = analysis.audit_attnres(artifact)
    assert artifact == before
    assert result["summary"]["calls"] == 7
    assert result["summary"]["conditional_dtype_calls"] == 4
    assert result["summary"]["unknown_delta_calls"] == 3
    assert not result["runtime_execution_verified"] and not result["product_metrics_modified"]
    assert result == analysis.audit_attnres(artifact)
    artifact.ir.nodes.pop()
    with pytest.raises(ValueError, match="call node missing"):
        analysis.audit_attnres(artifact)
    config["dsa_config"] = {"unsupported": True}
    with pytest.raises(ValueError, match="non-DSA"):
        analysis.audit_attnres(before)
