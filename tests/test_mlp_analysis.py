"""Independent C10 boundary, policy/header gap and source integrity checks."""

import copy
import csv
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_attnres_analysis import fixture_parameters
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import mlp_analysis as analysis
from model2hardware import mlp_sources as sources
from model2hardware.attnres_analysis import parameter_calls
from model2hardware.checkpoint import WeightEntry
from model2hardware.cli import json_text, write_output
from scripts.audit_kimi3_mlp import audit_csv

inventory = _inventory_fixture


def fixture_boundary():
    config, ck, layers = fixture_parameters()
    config.update(
        linear_attn_config={"kda_layers": [1, 3], "full_attn_layers": [2]},
        first_k_dense_replace=1,
        moe_layer_freq=1,
        mla_use_nope=True,
        tie_word_embeddings=False,
        hidden_act="situ",
        num_nextn_predict_layers=0,
        intermediate_size=12,
        moe_intermediate_size=4,
        num_shared_experts=2,
        routed_expert_hidden_size=4,
        routed_scaling_factor=1.0,
        quantization_config={
            "quant_method": "compressed-tensors",
            "ignore": ["re:.*shared_experts.*", r"re:.*mlp\.(gate|up|gate_up|down)_proj.*"],
            "config_groups": {
                "g": {
                    "targets": ["Linear"],
                    "format": "mxfp4-pack-quantized",
                    "input_activations": None,
                    "output_activations": None,
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "group_size": 32,
                        "strategy": "group",
                        "symmetric": True,
                    },
                }
            },
        },
    )
    for i in range(3):
        p = f"language_model.model.layers.{i}."
        p += "mlp." if i == 0 else "block_sparse_moe.shared_experts."
        inner = 12 if i == 0 else 8
        specs = [
            (p + n + "_proj.weight", s)
            for n, s in [("gate", (inner, 8)), ("up", (inner, 8)), ("down", (8, inner))]
        ]
        if i:
            p = f"language_model.model.layers.{i}.block_sparse_moe.routed_expert_"
            specs += [(p + "down_proj.weight", (4, 8)), (p + "up_proj.weight", (8, 4))]
        for n, s in specs:
            ck.entries[n] = WeightEntry(n, s, "BF16", 0, s[0] * s[1] * 2, "headers/test.header")
    calls = parameter_calls("s.decode", config, ck, layers)
    return config, ck, calls


def test_boundary_binding_unknown_moe_and_csv(tmp_path):
    config, ck, calls = fixture_boundary()
    before = copy.deepcopy((config, ck, calls))
    rows = analysis.layer_boundaries(config, ck, calls, "s.decode")
    assert [r["output_dtype_under_conditions"] for r in rows] == ["BF16", None, None]
    assert [r["shared_output_dtype"] for r in rows] == [None, "BF16", "BF16"]
    assert rows[0]["consumer"]["node_id"] == "s.decode.layer.001.pre_attention"
    assert not rows[0]["consumer"]["unresolved_dtype_arguments"]
    assert rows[-1]["consumer"]["node_id"] == "s.decode.final_attnres"
    assert rows[-1]["consumer"]["unresolved_dtype_arguments"] == ["delta"]
    assert sum(p["configuration_header_gap"] for r in rows for p in r["routed_projections"]) == 4
    assert (config, ck, calls) == before
    report = {"purpose": "synthetic", "layers": rows}
    records = list(csv.DictReader(io.StringIO(audit_csv(report))))
    restored = json.loads(records[0]["details_json"])
    restored["layers"] = [json.loads(r["details_json"]) for r in records[1:]]
    assert restored == report
    path = tmp_path / "report.json"
    write_output(path, json_text(report))
    write_output(path, json_text(restored))
    with pytest.raises(OSError):
        write_output(path, "changed")


@pytest.mark.parametrize("change", ["input", "header", "ignore"])
def test_dense_unknown_propagates(change):
    config, ck, calls = fixture_boundary()
    if change == "input":
        calls[1]["arguments"]["output"]["dtype"] = None
    elif change == "header":
        ck.entries.pop("language_model.model.layers.0.mlp.down_proj.weight")
    else:
        config["quantization_config"]["ignore"] = ["re:.*shared_experts.*"]
    rows = analysis.layer_boundaries(config, ck, calls, "s.decode")
    assert rows[0]["output_dtype_under_conditions"] is None
    assert rows[0]["consumer"]["unresolved_dtype_arguments"] == ["delta"]


@pytest.mark.parametrize(
    "change",
    [
        "binding",
        "duplicate",
        "shape",
        "dtype",
        "source",
        "quant",
        "activation",
        "target",
        "shared",
        "scale",
    ],
)
def test_contradictions_rejected(change):
    config, ck, calls = fixture_boundary()
    key = "language_model.model.layers.0.mlp.down_proj.weight"
    if change == "binding":
        calls[2]["delta_from"] = "layer.002.mlp"
    elif change == "duplicate":
        calls[-1] = calls[0]
    elif change == "shape":
        ck.entries[key] = replace(ck.entries[key], shape=(1, 1))
    elif change == "dtype":
        ck.entries[key] = replace(ck.entries[key], dtype="U8")
    elif change == "source":
        ck.files.clear()
    elif change == "quant":
        config["quantization_config"]["quant_method"] = "other"
    elif change == "activation":
        config["quantization_config"]["config_groups"]["g"]["input_activations"] = {"x": True}
    elif change == "target":
        config["quantization_config"]["config_groups"]["g"]["targets"] = ["Other"]
    elif change == "shared":
        config["num_shared_experts"] = 0
    else:
        config["routed_scaling_factor"] = 2.0
    with pytest.raises(ValueError):
        analysis.layer_boundaries(config, ck, calls, "s.decode")


def test_header_dtype_is_not_runtime_dtype_and_ignore_does_not_close_moe():
    config, ck, calls = fixture_boundary()
    key = "language_model.model.layers.0.mlp.down_proj.weight"
    ck.entries[key] = replace(ck.entries[key], dtype="F32")
    config["quantization_config"]["ignore"].append("re:.*routed_expert.*")
    rows = analysis.layer_boundaries(config, ck, calls, "s.decode")
    assert rows[0]["output_dtype_under_conditions"] == "BF16"
    assert rows[1]["output_dtype_under_conditions"] is None
    assert not any(p["configuration_header_gap"] for p in rows[1]["routed_projections"])
    # A new ignore would still not prove expert output or authorize changing the real config.
    assert all(p["runtime_output_dtype"] is None for p in rows[1]["routed_projections"])


def test_missing_routed_header_is_not_reported_as_verified_conflict():
    config, ck, calls = fixture_boundary()
    ck.entries.pop("language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj.weight")
    rows = analysis.layer_boundaries(config, ck, calls, "s.decode")
    assert not rows[1]["routed_projections"][1]["configuration_header_gap"]
    assert rows[1]["routed_projections"][1]["checkpoint"]["dtype"] is None


@pytest.fixture
def c10_inventory(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "c10.json"
    sources.run(root, receipt, fetch=True)
    return root, runtime, receipt, data


def test_source_restore_and_repeat(c10_inventory, monkeypatch):
    root, runtime, receipt, data = c10_inventory
    before = receipt.read_bytes()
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
def test_source_fails_closed(c10_inventory, change):
    root, runtime, receipt, _ = c10_inventory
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


def test_fixed_source_hashes_ranges_and_license():
    receipt = json.loads(sources.RECEIPT.read_bytes())
    assert [r["path"] for r in receipt["files"]] == list(sources.FILES)
    assert len(sources.FILES) == 7
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for row in receipt["files"]:
        raw = (root / row["path"]).read_bytes()
        assert len(raw) == row["bytes"]
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        assert (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == row["git_blob_sha1"]
        )
        assert row["path"] == "LICENSE" or b"SPDX-License-Identifier: Apache-2.0" in raw[:256]
    for _, name, first, last, _ in analysis.PROOFS:
        assert 1 <= first <= last <= len((root / name).read_bytes().splitlines())


def test_audit_orchestration_readonly_and_missing_nodes(monkeypatch):
    config, ck, calls = fixture_boundary()
    base = {
        "calls": calls,
        "evidence": {},
        "profile": "synthetic",
        "profile_sha256": "a" * 64,
        "input_snapshot": {},
        "conditions": [],
        "summary": {"conditional_dtype_calls": 4},
    }
    monkeypatch.setattr(analysis, "audit_attnres", lambda *a, **kw: copy.deepcopy(base))
    monkeypatch.setattr(analysis, "run", lambda *a, **kw: {"files": []})
    monkeypatch.setattr(analysis, "verify", lambda *a, **kw: {"files": []})
    monkeypatch.setattr(analysis, "PROOFS", ())
    monkeypatch.setattr(analysis, "_manifest_records", lambda *a: ({}, {}))
    monkeypatch.setattr(
        analysis,
        "load_kimi3_sources",
        lambda *a: SimpleNamespace(text_config=config, checkpoint=ck),
    )
    artifact = SimpleNamespace(
        scenario=SimpleNamespace(id="s"),
        ir=SimpleNamespace(
            nodes=[SimpleNamespace(id=f"s.decode.layer.{i:03d}.ffn") for i in range(3)]
        ),
    )
    before = copy.deepcopy(artifact)
    report = analysis.audit_mlp(artifact)
    assert artifact == before
    assert report["summary"]["attnres_conditional_dtype_calls"] == 5
    assert report["summary"]["attnres_unknown_delta_calls"] == 2
    assert report["summary"]["routed_configuration_header_gaps"] == 4
    assert not report["runtime_execution_verified"] and not report["product_metrics_modified"]
    assert report == analysis.audit_mlp(artifact)
    artifact.ir.nodes.pop()
    with pytest.raises(ValueError, match="FFN node missing"):
        analysis.audit_mlp(artifact)
