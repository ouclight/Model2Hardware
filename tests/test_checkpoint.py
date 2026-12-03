"""Independent header byte and binding checks. Synthetic evidence never enters sources/."""

import hashlib
import json
import struct
from dataclasses import replace

import pytest
from test_kimi3 import tiny_sources as _tiny_sources_fixture

from model2hardware import snapshots
from model2hardware.checkpoint import INDEX, assemble_checkpoint, parse_header, parse_index
from model2hardware.kimi3 import build_kimi3_decode
from model2hardware.weight_binding import bind_checkpoint, weight_bindings

tiny_sources = _tiny_sources_fixture

SHARD = "model-00001-of-000001.safetensors"
HEADER = "headers/" + SHARD + ".header"
PREFIX = "language_model.model.layers.0."


def raw_header(payload):
    data = json.dumps(payload).encode()
    return struct.pack("<Q", len(data)) + data


def install(tiny_sources, monkeypatch, entries):
    """Install independently specified tiny tensors in the temporary pinned receipt."""
    root, manifest, paths, scenario, config = tiny_sources
    base = paths["model/config.json"].parent
    offset, tensors = 0, {}
    for name, shape, dtype, nbytes in entries:
        tensors[name] = {"shape": shape, "dtype": dtype, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = raw_header(tensors)
    header_path = base / HEADER
    header_path.parent.mkdir(parents=True, exist_ok=True)
    header_path.write_bytes(raw)
    index_raw = json.dumps(
        {"metadata": {"total_size": offset}, "weight_map": {name: SHARD for name in tensors}}
    ).encode()
    index_path = base / INDEX
    index_path.write_bytes(index_raw)
    receipt = json.loads(manifest.read_bytes())
    receipt["files"] = [record for record in receipt["files"] if record["path"] != "model/" + INDEX]
    for logical, content in (("model/" + INDEX, index_raw), (HEADER, raw)):
        receipt["files"].append(
            {
                "path": logical,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "url": "https://example.invalid/" + logical,
                "scope": "header_only_not_weight_payload",
            }
        )
    raw = json.dumps(receipt).encode()
    manifest.write_bytes(raw)
    monkeypatch.setattr(snapshots, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    return root, manifest, header_path, scenario, config


def test_independent_header_bytes_scalar_and_empty():
    parsed = parse_header(
        raw_header(
            {
                "matrix": {"shape": [2, 3], "dtype": "BF16", "data_offsets": [0, 12]},
                "scalar": {"shape": [], "dtype": "F32", "data_offsets": [12, 16]},
                "empty": {"shape": [0, 4], "dtype": "U8", "data_offsets": [16, 16]},
            }
        ),
        HEADER,
    )
    assert [e.nbytes for e in parsed.values()] == [12, 4, 0]


@pytest.mark.parametrize(
    "value",
    [
        {"shape": [2, 3], "dtype": "BF16", "data_offsets": [0, 6]},
        {"shape": [True], "dtype": "U8", "data_offsets": [0, 1]},
        {"shape": [-1], "dtype": "U8", "data_offsets": [0, 1]},
        {"shape": [1], "dtype": "mystery", "data_offsets": [0, 1]},
        {"shape": [1], "dtype": "U8", "data_offsets": [False, 1]},
        {"shape": [1], "dtype": "U8", "data_offsets": [2, 1]},
        {"shape": [1], "dtype": "U8", "data_offsets": [1, 2]},
    ],
)
def test_bad_header_fields_rejected(value):
    with pytest.raises(ValueError):
        parse_header(raw_header({"w": value}), HEADER)


def test_duplicate_keys_and_offsets_rejected():
    payload = b'{"x":{},"x":{}}'
    with pytest.raises(ValueError, match="duplicate"):
        parse_header(struct.pack("<Q", len(payload)) + payload, HEADER)
    with pytest.raises(ValueError, match="overlap"):
        parse_header(
            raw_header(
                {name: {"shape": [2], "dtype": "U8", "data_offsets": [0, 2]} for name in ("a", "b")}
            ),
            HEADER,
        )
    with pytest.raises(ValueError, match="length"):
        parse_header(b"short", HEADER)


@pytest.mark.parametrize("shard", ["../escape", "/model.safetensors", "x\\y", "model.py", ""])
def test_index_paths_rejected(shard):
    with pytest.raises(ValueError):
        parse_index(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": {"w": shard}}).encode()
        )


def test_loader_adds_header_hash_and_rejects_corruption(tiny_sources, monkeypatch):
    root, manifest, header, _, _ = install(
        tiny_sources, monkeypatch, [(PREFIX + "self_attn.A_log", [3], "F32", 12)]
    )
    loaded = snapshots.load_kimi3_sources(root, manifest)
    assert loaded.checkpoint.total_bytes == 12
    assert loaded.snapshot.files[-1].path == HEADER
    assert loaded.snapshot.files[-1].sha256 == hashlib.sha256(header.read_bytes()).hexdigest()
    header.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="pinned evidence"):
        snapshots.load_kimi3_sources(root, manifest)
    header.unlink()
    with pytest.raises(FileNotFoundError):
        snapshots.load_kimi3_sources(root, manifest)


def test_header_symlink_rejected(tiny_sources, monkeypatch, tmp_path):
    root, manifest, header, _, _ = install(tiny_sources, monkeypatch, [("w", [1], "U8", 1)])
    saved = tmp_path / "saved-header"
    header.rename(saved)
    header.symlink_to(saved)
    with pytest.raises(ValueError, match="symbolic"):
        snapshots.load_kimi3_sources(root, manifest)


def test_assembly_rejects_missing_wrong_shard_and_total(tiny_sources, monkeypatch):
    root, manifest, _, _, _ = install(tiny_sources, monkeypatch, [("w", [2], "BF16", 4)])
    checkpoint = snapshots.load_kimi3_sources(root, manifest).checkpoint
    headers = {SHARD: checkpoint.entries}
    for mapping, total in (
        ({"w": SHARD}, 3),
        ({"w": SHARD, "absent": SHARD}, 4),
        ({"w": "model-00002-of-000002.safetensors"}, 4),
    ):
        with pytest.raises(ValueError):
            assemble_checkpoint(mapping, total, headers, checkpoint.files)


def test_partial_mapping_runtime_bytes_and_unused_weights(tiny_sources, monkeypatch):
    entries = [
        (PREFIX + "self_attn.A_log", [3], "F32", 12),  # 2 logical heads, not 3.
        (PREFIX + "self_attn.dt_bias", [8], "F32", 32),
        (PREFIX + "self_attn.q_proj.weight", [8, 8], "BF16", 128),
        (PREFIX + "self_attention_res_norm.weight", [8], "F32", 32),
        (PREFIX + "self_attention_res_proj.weight", [1, 8], "BF16", 16),
        ("language_model.unrecognized.weight", [1], "BF16", 2),
        ("vision_tower.weight", [2], "F32", 8),
    ]
    root, manifest, _, scenario, config = install(tiny_sources, monkeypatch, entries)
    artifact = build_kimi3_decode(scenario, sources_root=root, manifest_path=manifest)
    sources = snapshots.load_kimi3_sources(root, manifest)
    report = bind_checkpoint(
        artifact.ir,
        config,
        sources.checkpoint,
        {f.path: f.url for f in sources.snapshot.code_sources[0].files},
    )
    summary = report["summary"]
    assert summary["checkpoint_text_bytes"] == 222
    assert summary["checkpoint_total_bytes"] == 230
    assert summary["unused_checkpoint_bytes"] == 48
    assert summary["runtime_weight_known_subtotal"] == 40  # 2*4 + 8*4, not 12+32.
    assert summary["unmapped_checkpoint_names"] == ["language_model.unrecognized.weight"]
    assert summary["unmapped_ir_weights"] == []
    assert summary["missing_bindings"] > 0
    phase = scenario.id + ".decode"
    tensors = {t.id: t for t in artifact.ir.tensors}
    a_log = tensors[phase + ".layer.000.attention.recurrence.A_log"]
    assert a_log.shape.value == [2] and a_log.stored_shape.value == [2]
    assert a_log.storage_dtype.value == "FP32"
    assert a_log.compute_dtype.value is None
    projection = tensors[phase + ".layer.000.attention.q_proj.weight"]
    assert projection.storage_dtype.value is None
    assert "128" in projection.evidence[-1].explanation  # Checkpoint bytes only.
    root_capacity = next(
        row.metric
        for row in artifact.analysis.metrics
        if row.node_id == scenario.id and row.name == "resident_capacity"
    )
    assert root_capacity.value is None and root_capacity.known_subtotal == 40
    metrics = {(row.node_id, row.name): row.metric for row in artifact.analysis.metrics}
    # C3 registers mandatory parameter payloads, not complete materialization.
    assert metrics[scenario.id, "logical_read"].value is None
    assert metrics[scenario.id, "logical_read"].known_subtotal == 40
    assert metrics[scenario.id, "logical_write"].value is None
    assert metrics[phase + ".layer.003.attention.w_uk", "logical_read"].value == 0


@pytest.mark.parametrize(
    "name,shape,dtype,nbytes",
    [
        ("self_attn.A_log", [1], "F32", 4),
        ("self_attn.A_log", [2], "BF16", 4),
        ("self_attn.q_proj.weight", [4, 16], "BF16", 128),
    ],
)
def test_conflicting_weight_metadata_rejected(
    tiny_sources, monkeypatch, name, shape, dtype, nbytes
):
    root, manifest, _, scenario, _ = install(
        tiny_sources, monkeypatch, [(PREFIX + name, shape, dtype, nbytes)]
    )
    with pytest.raises(ValueError, match="binding shape/dtype"):
        build_kimi3_decode(scenario, sources_root=root, manifest_path=manifest)


def test_explicit_mapping_not_by_elements_or_labels(tiny_sources):
    _, _, _, scenario, config = tiny_sources
    phase = scenario.id + ".decode"
    bindings = {b.tensor: b for b in weight_bindings(config, phase) if b.tensor is not None}
    head = bindings[phase + ".lm_head.projection.weight"]
    assert head.logical_shape == (8, 20) and head.parts[0].shape == (20, 8)
    assert head.parts[0].name == "language_model.lm_head.weight"
    kv = bindings[phase + ".layer.003.attention.kv_b_weight"]
    assert kv.parts[0].shape == (8, 3) and kv.logical_shape == (3, 2, 4)
    conv = bindings[phase + ".layer.000.attention.convolution.weight"]
    assert [p.name for p in conv.parts] == [PREFIX + f"self_attn.{k}_conv1d.weight" for k in "qkv"]
    config = dict(config, routed_expert_hidden_size=64, moe_intermediate_size=32)
    bindings = {b.tensor: b for b in weight_bindings(config, phase)}
    gate = bindings[phase + ".layer.001.ffn.selected_experts.gate_bank"]
    down = bindings[phase + ".layer.001.ffn.selected_experts.down_bank"]
    assert gate.logical_shape == (5, 64, 32)
    assert [p.shape for p in gate.parts] == [(32, 32), (32, 2)]
    assert gate.parts[0].names()[4].endswith("experts.4.w1.weight_packed")
    assert [p.shape for p in down.parts] == [(64, 16), (64, 1)]
    assert down.parts[0].names()[0].endswith("experts.0.w2.weight_packed")


def test_duplicate_checkpoint_claim_rejected(tiny_sources, monkeypatch):
    root, manifest, _, scenario, config = tiny_sources
    artifact = build_kimi3_decode(scenario, sources_root=root, manifest_path=manifest)
    sources = snapshots.load_kimi3_sources(root, manifest)
    bindings = weight_bindings(config, scenario.id + ".decode")
    bindings[1] = replace(bindings[1], parts=bindings[0].parts)
    monkeypatch.setattr("model2hardware.weight_binding.weight_bindings", lambda *args: bindings)
    with pytest.raises(ValueError, match="more than once"):
        bind_checkpoint(artifact.ir, config, sources.checkpoint, {})


@pytest.mark.parametrize("case", ["complete", "missing_scale", "wrong_group", "wrong_packed_shape"])
def test_expert_bank_pairs_not_topk_or_u8_precision(tiny_sources, monkeypatch, case):
    root, manifest, _, scenario, config = tiny_sources
    artifact = build_kimi3_decode(scenario, sources_root=root, manifest_path=manifest)
    tensor_id = scenario.id + ".decode.layer.001.ffn.selected_experts.gate_bank"
    config = dict(
        config,
        routed_expert_hidden_size=64,
        moe_intermediate_size=32,
        quantization_config={
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {
                        "num_bits": 4,
                        "group_size": 16 if case == "wrong_group" else 32,
                        "scale_dtype": "torch.uint8",
                        "strategy": "group",
                        "symmetric": True,
                        "type": "float",
                    }
                }
            },
        },
    )
    binding = next(
        b for b in weight_bindings(config, scenario.id + ".decode") if b.tensor == tensor_id
    )
    monkeypatch.setattr("model2hardware.weight_binding.weight_bindings", lambda *args: [binding])
    tensor = next(t for t in artifact.ir.tensors if t.id == tensor_id)
    tensor.shape.value = [5, 64, 32]
    entries = []
    for expert in range(5):
        prefix = f"language_model.model.layers.1.block_sparse_moe.experts.{expert}.w1."
        shape = [16, 64] if case == "wrong_packed_shape" and expert == 4 else [32, 32]
        entries.append((prefix + "weight_packed", shape, "U8", 1024))
        if case != "missing_scale" or expert != 4:
            entries.append((prefix + "weight_scale", [32, 2], "U8", 64))
    root, manifest, _, _, _ = install(tiny_sources, monkeypatch, entries)
    sources = snapshots.load_kimi3_sources(root, manifest)
    if case in {"wrong_group", "wrong_packed_shape"}:
        with pytest.raises(ValueError):
            bind_checkpoint(artifact.ir, config, sources.checkpoint, {})
        return
    report = bind_checkpoint(artifact.ir, config, sources.checkpoint, {})
    row = report["bindings"][0]
    if case == "missing_scale":
        assert row["checkpoint_bytes"] is None
        assert row["checkpoint_known_bytes"] == 5376
        assert row["missing_names"] == [
            "language_model.model.layers.1.block_sparse_moe.experts.4.w1.weight_scale"
        ]
    else:
        # Five resident checkpoint experts, not two selected slots; scale costs 320 B.
        assert row["checkpoint_bytes"] == 5440
        assert report["summary"]["checkpoint_text_bytes_by_category"] == {
            "expert_packed": 5120,
            "expert_scale": 320,
        }
    assert row["runtime_capacity_bytes"] is None
    assert tensor.storage_dtype.value is None and tensor.compute_dtype.value is None


def test_mla_aliases_do_not_create_checkpoint_copies(tiny_sources, monkeypatch):
    name = "language_model.model.layers.3.self_attn.kv_b_proj.weight"
    root, manifest, _, scenario, _ = install(
        tiny_sources, monkeypatch, [(name, [8, 3], "BF16", 48)]
    )
    artifact = build_kimi3_decode(scenario, sources_root=root, manifest_path=manifest)
    prefix = scenario.id + ".decode.layer.003.attention."
    tensors = {t.id: t for t in artifact.ir.tensors}
    assert (
        len({tensors[prefix + n].storage_id for n in ("kv_b_weight", "w_uk.out", "w_uv.out")}) == 1
    )
    storage = next(
        s for s in artifact.ir.storages if s.id == tensors[prefix + "kv_b_weight"].storage_id
    )
    assert storage.capacity.value is None
    assert "48" in tensors[prefix + "kv_b_weight"].evidence[-1].explanation


def test_header_inventory_is_mandatory(tiny_sources, monkeypatch):
    root, manifest, _, _, _ = tiny_sources
    receipt = json.loads(manifest.read_bytes())
    receipt["files"] = [f for f in receipt["files"] if f["path"] != "model/" + INDEX]
    raw = json.dumps(receipt).encode()
    manifest.write_bytes(raw)
    monkeypatch.setattr(snapshots, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="required checkpoint"):
        snapshots.load_kimi3_sources(root, manifest)
