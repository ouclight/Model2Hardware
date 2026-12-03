"""Synthetic pinned receipts live only in pytest temporary directories, never sources/."""

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from model2hardware import scenarios, snapshots
from model2hardware.analysis import dense_matmul_counts, partial_matmul_analysis
from model2hardware.checkpoint import INDEX
from model2hardware.cli import MAX_INPUT_BYTES, json_text, main
from model2hardware.contracts import Artifact, KnownText, Scenario
from model2hardware.exports import nodes_csv
from model2hardware.kimi3 import _layer_kinds, build_kimi3_decode


@pytest.fixture
def tiny_sources(tmp_path, monkeypatch):
    # Deliberately tiny dimensions. The test-only receipt/hash override cannot enter the catalog.
    full_layers = [4, 8, 12, 13]
    config = {
        "num_hidden_layers": 13,
        "hidden_size": 8,
        "vocab_size": 20,
        "intermediate_size": 12,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "attn_res_block_size": 12,
        "kv_lora_rank": 3,
        "qk_rope_head_dim": 2,
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "mla_use_nope": True,
        "tie_word_embeddings": False,
        "num_nextn_predict_layers": 0,
        "max_position_embeddings": 8192,
        "num_attention_heads": 2,
        "q_lora_rank": 3,
        "qk_nope_head_dim": 2,
        "v_head_dim": 2,
        "num_experts": 5,
        "num_experts_per_token": 2,
        "routed_expert_hidden_size": 4,
        "moe_intermediate_size": 3,
        "num_shared_experts": 2,
        "rms_norm_eps": 1e-5,
        "mla_use_output_gate": True,
        "latent_moe_use_norm": True,
        "moe_renormalize": True,
        "moe_router_activation_func": "sigmoid",
        "topk_method": "noaux_tc",
        "use_grouped_topk": True,
        "num_expert_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "linear_attn_config": {
            "num_heads": 2,
            "head_dim": 4,
            "short_conv_kernel_size": 4,
            "full_attn_layers": full_layers,
            "kda_layers": [i for i in range(1, 14) if i not in full_layers],
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    }
    root = tmp_path / "public-synthetic-cache"
    records = []
    paths = {}
    for category, files, base in (
        (
            "model",
            (*snapshots.MODEL_FILES, INDEX),
            f"models/{scenarios.MODEL_REPOSITORY}/{scenarios.MODEL_COMMIT}",
        ),
        ("runtime", snapshots.RUNTIME_FILES, f"runtimes/vllm/{snapshots.RUNTIME_COMMIT}"),
    ):
        for name in files:
            content = (
                json.dumps({"text_config": config}).encode()
                if name == "config.json"
                else b'{"metadata":{"total_size":0},"weight_map":{}}'
                if name == INDEX
                else b'raise RuntimeError("synthetic source must never execute")\n'
            )
            path = root / base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            paths[f"{category}/{name}"] = path
            digest = hashlib.sha256(content).hexdigest()
            if name == "config.json":
                monkeypatch.setattr(scenarios, "CONFIG_SHA256", digest)
            records.append(
                {
                    "path": f"{category}/{name}",
                    "sha256": digest,
                    "bytes": len(content),
                    "url": f"https://example.invalid/synthetic/{name}",
                }
            )
    receipt = {
        "model": scenarios.MODEL_REPOSITORY,
        "model_commit": scenarios.MODEL_COMMIT,
        "requested_revision": "main",
        "runtime": "vLLM v0.34.0",
        "runtime_commit": snapshots.RUNTIME_COMMIT,
        "files": records,
        "collected_at": "2026-01-01T00:00:00+00:00",
    }
    manifest = tmp_path / "synthetic-receipt.json"
    raw = json.dumps(receipt).encode()
    manifest.write_bytes(raw)
    monkeypatch.setattr(snapshots, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    scenario = scenarios.make_kimi3_decode_scenario(
        sources_root=root, target_tokens_per_second=20.0, history_tokens=5
    )
    return root, manifest, paths, scenario, config


def build(tiny_sources, scenario=None):
    root, manifest, _, baseline, _ = tiny_sources
    return build_kimi3_decode(
        baseline if scenario is None else scenario, sources_root=root, manifest_path=manifest
    )


def test_verified_subset_and_snapshot(tiny_sources):
    root, manifest, _, _, _ = tiny_sources
    loaded = snapshots.load_kimi3_sources(root, manifest)
    assert loaded.snapshot.repository == scenarios.MODEL_REPOSITORY
    assert loaded.snapshot.commit == scenarios.MODEL_COMMIT
    assert [f.path for f in loaded.snapshot.files] == [*snapshots.MODEL_FILES, INDEX]
    runtime = loaded.snapshot.code_sources[0]
    assert runtime.commit == snapshots.RUNTIME_COMMIT
    assert [f.path for f in runtime.files] == list(snapshots.RUNTIME_FILES)
    assert loaded.text_config["hidden_size"] == 8


@pytest.mark.parametrize(
    "logical",
    [
        "model/config.json",
        "runtime/" + snapshots.RUNTIME_MODEL,
        "runtime/" + snapshots.RUNTIME_RECURRENCE,
        "runtime/" + snapshots.RUNTIME_ATTNRES,
        "runtime/" + snapshots.RUNTIME_CONV,
        "runtime/" + snapshots.RUNTIME_ACTIVATION,
    ],
)
def test_corrupted_or_missing_evidence_rejected(tiny_sources, logical):
    root, manifest, paths, _, _ = tiny_sources
    paths[logical].write_bytes(b"altered")
    with pytest.raises(ValueError, match="pinned evidence"):
        snapshots.load_kimi3_sources(root, manifest)
    paths[logical].unlink()
    with pytest.raises(FileNotFoundError):
        snapshots.load_kimi3_sources(root, manifest)


def test_manifest_pin_is_required(tiny_sources):
    root, manifest, _, _, _ = tiny_sources
    manifest.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pinned evidence"):
        snapshots.load_kimi3_sources(root, manifest)


@pytest.mark.parametrize("symlink_root", [True, False])
def test_evidence_symlinks_rejected(tiny_sources, tmp_path, symlink_root):
    root, manifest, paths, _, _ = tiny_sources
    if symlink_root:
        link = tmp_path / "linked-cache"
        link.symlink_to(root, target_is_directory=True)
        root = link
    else:
        source = paths["model/config.json"]
        saved = tmp_path / "saved-config"
        source.rename(saved)
        source.symlink_to(saved)
    with pytest.raises(ValueError, match="symbolic links"):
        snapshots.load_kimi3_sources(root, manifest)


def test_config_layer_partition_is_explicit(tiny_sources):
    config = tiny_sources[4]
    result = _layer_kinds(config)
    assert len(result) == 13
    assert result[0] == ("KDA", "dense")
    assert [i for i, row in enumerate(result) if row[0] == "MLA"] == [3, 7, 11, 12]
    config["linear_attn_config"]["kda_layers"].append(4)
    with pytest.raises(ValueError, match="partition"):
        _layer_kinds(config)


def test_real_layer_rule_93_layers_without_real_weights(tiny_sources):
    config = tiny_sources[4]
    config["num_hidden_layers"] = 93
    full = list(range(4, 93, 4)) + [93]
    config["linear_attn_config"]["full_attn_layers"] = full
    config["linear_attn_config"]["kda_layers"] = [i for i in range(1, 94) if i not in full]
    result = _layer_kinds(config)
    assert result.count(("KDA", "dense")) == 1
    assert result.count(("KDA", "MoE")) == 68
    assert result.count(("MLA", "MoE")) == 24


@pytest.mark.parametrize(
    "field,value",
    [
        ("analysis_plan", "another-plan"),
        ("output_boundary", "logits"),
        ("max_sequence_tokens", 99999),
        ("batch_size", 2),
    ],
)
def test_scenario_is_revalidated(tiny_sources, field, value):
    scenario = tiny_sources[3].model_copy(update={field: value})
    with pytest.raises(ValueError):
        build(tiny_sources, scenario)


def test_format_override_and_extra_conditions_are_not_silently_ignored(tiny_sources):
    scenario = tiny_sources[3]
    for name in ("kda_state_dtype", "unrecognized_option"):
        changed = scenario.model_copy(deep=True)
        changed.formats_and_conditions[name] = KnownText(value="BF16", reason=None)
        with pytest.raises(ValueError, match="format overrides"):
            build(tiny_sources, changed)


def test_partial_graph_boundaries_and_unchanged_schema(tiny_sources):
    artifact = build(tiny_sources)
    assert artifact.schema_version == "0.1.0-draft.1"
    assert artifact.semantic_coverage == "not_verified"
    assert artifact.analysis.completeness == "partial"
    assert artifact.device_recommendation.status == "unavailable"
    assert artifact.runtime_bindings == []
    layers = [node for node in artifact.ir.nodes if node.kind == "layer_group"]
    assert [node.layer_indices for node in layers] == [[i] for i in range(13)]
    operators = [node for node in artifact.ir.nodes if node.kind == "operator"]
    assert sum(node.operator == "matmul" for node in operators) == 168
    assert sum(node.operator == "argmax" for node in operators) == 1
    for node in operators:
        if node.operator.startswith("unexpanded."):
            assert node.support == "unsupported" and node.unsupported_reason
    assert all(
        "rope" not in node.operator.lower() and "dsa" not in node.operator.lower()
        for node in operators
    )
    assert all(t.storage_dtype.value is None for t in artifact.ir.tensors)
    assert {t.compute_dtype.value for t in artifact.ir.tensors} == {None, "FP32"}
    assert all(s.capacity.value is None for s in artifact.ir.storages)
    assert Artifact.model_validate_json(artifact.model_dump_json()) == artifact
    assert len(json_text(artifact.model_dump(mode="json")).encode()) < MAX_INPUT_BYTES


def test_attnres_blocks_are_cross_layer_activations_not_token_state(tiny_sources):
    artifact = build(tiny_sources)
    tensors = artifact.ir.tensors
    blocks = [t for t in tensors if t.id.endswith(".block_write.copy.out")]
    assert len(blocks) == 2  # layer 0 and layer 12
    assert ".layer.000." in blocks[0].producer
    assert any(".layer.012.pre_attention." in item for item in blocks[0].consumers)
    assert any(".final_attnres." in item for item in blocks[0].consumers)
    assert not any(".layer.012.pre_attention." in item for item in blocks[1].consumers)
    assert any(".layer.012.pre_ffn." in item for item in blocks[1].consumers)
    stores = {storage.id: storage for storage in artifact.ir.storages}
    assert all(
        t.role == "intermediate" and stores[t.storage_id].category == "activation" for t in blocks
    )


def test_state_dimensions_and_no_current_step_back_edges(tiny_sources):
    artifact = build(tiny_sources)
    states = [t for t in artifact.ir.tensors if t.role == "state_input"]
    assert sum(".latent_kv." in t.id for t in states) == 4
    assert sum(".recurrent." in t.id for t in states) == 9
    assert sum(".conv_history." in t.id for t in states) == 9
    outputs = {t.storage_id: t for t in artifact.ir.tensors if t.role == "state_output"}
    for state in states:
        updated = outputs[state.storage_id]
        assert updated.id != state.id
        assert updated.producer != state.consumers[0]  # Read/compute/write are now separate.
        assert updated.consumers == []
        if ".latent_kv." in state.id:
            assert state.shape.value == [1, 5, 5]
            assert updated.shape.value == [1, 6, 5]
        elif ".recurrent." in state.id:
            assert state.shape.value == updated.shape.value == [1, 2, 4, 4]
        else:
            assert state.shape.value == updated.shape.value == [1, 3, 2, 4, 3]


@pytest.mark.parametrize("history", [0, 8191])
def test_state_history_boundaries_without_allocating_arrays(tiny_sources, history):
    scenario = tiny_sources[3].model_copy(update={"history_tokens": history})
    artifact = build(tiny_sources, scenario)
    kv = [t for t in artifact.ir.tensors if ".latent_kv" in t.id]
    assert len(kv) == 8  # Four inputs and four writes, including zero/max history.
    assert all(t.shape.value[1] == history + (t.role == "state_output") for t in kv)


@pytest.mark.parametrize("dimensions,expected", [((1, 4, 3), (12, 24)), ((2, 3, 4), (24, 48))])
def test_matmul_against_independent_operation_enumeration(dimensions, expected):
    m, k, n = dimensions
    count = 0
    for _row in range(m):
        for _column in range(n):
            for _reduction in range(k):
                count += 1
    assert dense_matmul_counts(*dimensions) == expected == (count, 2 * count)


@pytest.mark.parametrize("dimension", [0, -1, True, 1.5, "2"])
def test_matmul_rejects_invalid_dimensions(dimension):
    with pytest.raises(ValueError):
        dense_matmul_counts(1, dimension, 3)


def test_unknown_rollup_and_no_double_count(tiny_sources):
    artifact = build(tiny_sources)
    rows = {(row.node_id, row.name): row for row in artifact.analysis.metrics}
    root = artifact.scenario.id
    assert rows[root, "macs"].metric.value is None
    assert rows[root, "macs"].metric.status == "incomplete"
    ordinary = 448 + 9 * 400 + 4 * 152 + 12 * 248
    # Independently: two state matvecs per KDA, four latent MLA contractions,
    # three projections for each selected expert (not all five resident experts).
    expected = ordinary + 9 * (2 * 2 * 4 * 4) + 4 * (12 + 60 + 36 + 12) + 12 * (3 * 2 * 4 * 3)
    assert rows[root, "macs"].metric.known_subtotal == expected
    assert rows[root, "flops"].metric.known_subtotal > 2 * expected
    for name in (root, root + ".decode"):
        assert rows[name, "macs"].metric.known_subtotal == expected
    dense = root + ".decode.layer.000.ffn"
    assert rows[dense, "macs"].metric.value == 288
    assert rows[dense, "flops"].metric.value == 576 + 6 * 12  # SiTU scalar arithmetic.
    assert all(row.precision.value is None for row in rows.values())
    assert {row.name for row in rows.values()} == {
        "macs",
        "flops",
        "special_operations",
        "resident_capacity",
        "logical_read",
        "logical_write",
    }


def test_unregistered_matmul_is_unknown_not_zero(tiny_sources):
    artifact = build(tiny_sources)
    analysis = partial_matmul_analysis(artifact.ir, {})
    root = next(row for row in analysis.metrics if row.node_id == artifact.scenario.id)
    assert root.metric.value is None and root.metric.known_subtotal == 0
    with pytest.raises(ValueError, match="existing matmul"):
        partial_matmul_analysis(artifact.ir, {"nonexistent": (1, 2, 3)})


def test_matmul_counts_require_matching_tensor_dimensions(tiny_sources):
    artifact = build(tiny_sources)
    projection = next(node.id for node in artifact.ir.nodes if node.operator == "matmul")
    with pytest.raises(ValueError, match="disagree"):
        partial_matmul_analysis(artifact.ir, {projection: (1, 999, 12)})


def test_registered_unsupported_projection_is_not_counted(tiny_sources):
    artifact = build(tiny_sources)
    projection = next(node for node in artifact.ir.nodes if node.operator == "matmul")
    projection.support = "unsupported"
    projection.unsupported_reason = "test-only unresolved projection semantics"
    result = partial_matmul_analysis(artifact.ir, {projection.id: (1, 8, 8)})
    assert all(row.metric.value is None for row in result.metrics)


def test_rate_changes_do_not_change_workload_and_replay_is_deterministic(tiny_sources):
    first = build(tiny_sources)
    second = build(tiny_sources)
    assert json_text(first.model_dump(mode="json")) == json_text(second.model_dump(mode="json"))
    changed = build(
        tiny_sources, tiny_sources[3].model_copy(update={"target_tokens_per_second": 40.0})
    )
    assert changed.ir == first.ir
    assert changed.analysis == first.analysis
    assert nodes_csv(first) == nodes_csv(second)


def test_csv_matches_json_and_preserves_unknowns(tiny_sources):
    artifact = build(tiny_sources)
    rows = list(csv.DictReader(io.StringIO(nodes_csv(artifact))))
    assert len(rows) == len(artifact.analysis.metrics)
    root = rows[0]
    assert root["value"] == "" and root["status"] == "incomplete"
    assert root["known_subtotal"] == "9552"  # Ordinary + KDA + latent MLA + selected experts.
    assert root["precision"] == "" and root["precision_reason"]
    assert root["semantic_coverage"] == "not_verified"
    for row, metric in zip(rows, artifact.analysis.metrics, strict=True):
        assert row["node_id"] == metric.node_id and row["metric"] == metric.name
        assert row["value"] == ("" if metric.metric.value is None else str(metric.metric.value))


def test_cli_build_export_validate_and_replay(tiny_sources, tmp_path, capsys):
    root, manifest, _, _, _ = tiny_sources
    output, table = tmp_path / "partial.json", tmp_path / "nodes.csv"
    args = [
        "build-kimi3",
        "--target-tokens-per-second",
        "20",
        "--history-tokens",
        "5",
        "--sources-root",
        str(root),
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--nodes-csv",
        str(table),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "partial"
    artifact = Artifact.model_validate_json(output.read_bytes())
    assert artifact.purpose == "model_analysis"
    assert table.read_text() == nodes_csv(artifact)
    before = output.read_bytes(), table.read_bytes()
    assert main(args) == 0
    capsys.readouterr()
    assert before == (output.read_bytes(), table.read_bytes())
    assert main(["validate", str(output)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["scope"] == "structure_only" and summary["unsupported_node_ids"]
    table.write_text("existing user file")
    assert main(args) == 3
    assert table.read_text() == "existing user file"


def test_cli_rejects_colliding_exports(tiny_sources, tmp_path, capsys):
    output = tmp_path / "same"
    assert (
        main(
            [
                "build-kimi3",
                "--target-tokens-per-second",
                "20",
                "--output",
                str(output),
                "--nodes-csv",
                str(output),
            ]
        )
        == 2
    )
    assert not output.exists()
    assert json.loads(capsys.readouterr().err)["error"] == "invalid_input"


def test_cli_requires_explicit_rate(capsys):
    with pytest.raises(SystemExit) as error:
        main(["build-kimi3"])
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().err)["error"] == "invalid_arguments"


def test_approved_receipt_pin_matches_repository():
    manifest = Path(__file__).parents[1] / snapshots.DEFAULT_MANIFEST
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == snapshots.MANIFEST_SHA256


def test_input_scenario_survives_roundtrip(tiny_sources):
    original = tiny_sources[3]
    replayed = Scenario.model_validate_json(original.model_dump_json())
    assert build(tiny_sources, replayed) == build(tiny_sources, original)
