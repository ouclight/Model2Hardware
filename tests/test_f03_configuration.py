"""F03-C1: explicit v3 selection, inherited KDA conditions and source integrity."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_kimi3 import tiny_sources as _tiny

from model2hardware import cli, kimi3, mla_conditions
from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.contracts import Scenario, WorkloadIR
from model2hardware.kimi3_ops import mla
from model2hardware.runtime_profile import (
    CONV_PROFILE,
    DEFAULT_PROFILE,
    MLA_PLAN,
    MLA_PROFILE,
    MLA_PROFILE_SHA256,
    MLA_SCOPE,
    load_runtime_baseline,
)
from model2hardware.scenarios import make_kimi3_decode_scenario
from model2hardware.snapshots import load_kimi3_sources


def scenario(path=MLA_PROFILE):
    return make_kimi3_decode_scenario(
        sources_root=Path("sources"), target_tokens_per_second=20, runtime_profile_path=path
    )


def test_v3_inherits_only_approved_kda_settings():
    previous = load_runtime_baseline(CONV_PROFILE)
    current = load_runtime_baseline(MLA_PROFILE)
    assert current.is_mla and current.is_conv and previous.is_conv and not previous.is_mla
    assert current.sha256 == MLA_PROFILE_SHA256
    assert current.as_dict() == json.loads(MLA_PROFILE.read_bytes())
    assert dict(current.settings) == {
        **dict(previous.settings),
        "mla_attention_backend": "TRITON_MLA",
        "mla_case": "k3_dense_triton_bf16_cold_v1",
    }
    with pytest.raises(ValueError):
        replace(current, sha256=previous.sha256).validate()
    with pytest.raises(ValueError):
        replace(current, settings=previous.settings).validate()


def test_scenario_roundtrip():
    v3 = scenario()
    assert v3.analysis_plan == MLA_PLAN
    assert Scenario.model_validate_json(v3.model_dump_json()) == v3
    assert v3.evidence[-1].explanation == MLA_SCOPE
    values = {k: v.value for k, v in v3.formats_and_conditions.items()}
    assert values["mla_attention_backend"] == "TRITON_MLA"
    assert values["mla_slot_dtype"] == "int64"
    assert values["state_index_dtype"] == "int32"
    assert values["mla_cache_dtype"] == "bfloat16"
    assert values["cache_block_size"] is values["state_pool_slots"] is None
    assert values["mla_case_manifest_sha256"] == mla_conditions.MLA_CASES_SHA256
    assert values["decode_backend"] == "auto"
    assert values["runtime_profile_sha256"] == MLA_PROFILE_SHA256


@pytest.mark.parametrize("path", [None, DEFAULT_PROFILE, CONV_PROFILE])
def test_plan_isolation(path):
    other = load_runtime_baseline(path) if path else None
    for case, profile in [
        (scenario(), other),
        (scenario(path), load_runtime_baseline(MLA_PROFILE)),
    ]:
        with pytest.raises(ValueError, match="supported KIMI baseline"):
            kimi3._check_scenario(case, Path("sources"), runtime_profile=profile)


@pytest.mark.parametrize(
    "key",
    [
        "mla_case",
        "mla_attention_backend",
        "mla_slot_dtype",
        "runtime_profile_sha256",
        "mla_case_manifest_sha256",
        "case_manifest_sha256",
        "state_index_dtype",
    ],
)
def test_condition_tampering(key):
    bad = scenario()
    bad.formats_and_conditions[key].value = "other"
    with pytest.raises(ValueError, match="format overrides"):
        kimi3._check_scenario(
            bad, Path("sources"), runtime_profile=load_runtime_baseline(MLA_PROFILE)
        )


@pytest.mark.parametrize(
    "change", ["backend", "missing", "extra", "old_id", "slot", "type", "hash"]
)
def test_cli_rejects_unapproved_profile_without_output(tmp_path, change, capsys):
    data = json.loads(MLA_PROFILE.read_bytes())
    settings = data["settings"]
    if change == "backend":
        settings["mla_attention_backend"] = "FLASHINFER_MLA"
    elif change == "missing":
        del settings["mla_case"]
    elif change == "extra":
        settings["sm_count"] = 1
    elif change == "old_id":
        data["profile_id"] = load_runtime_baseline(CONV_PROFILE).profile_id
    elif change == "slot":
        settings["state_index_dtype"] = "int64"
    elif change == "type":
        settings["tensor_parallel_size"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    for command in ("scenario", "build-kimi3"):
        args = [
            command,
            "--target-tokens-per-second",
            "20",
            "--runtime-profile",
            str(path),
            "--output",
            str(tmp_path / "out.json"),
        ]
        if command == "build-kimi3":
            args.extend(["--nodes-csv", str(tmp_path / "nodes.csv")])
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert list(tmp_path.iterdir()) == [path]


def test_manifest_tampering_isolated_to_v3(monkeypatch, tmp_path):
    path = tmp_path / "conditions.json"
    path.write_bytes(mla_conditions.MLA_CASES.read_bytes() + b" ")
    monkeypatch.setattr(mla_conditions, "MLA_CASES", path)
    with pytest.raises(ValueError, match="hash"):
        scenario()
    assert scenario(CONV_PROFILE).analysis_plan != MLA_PLAN


def test_missing_implementation(tmp_path):
    with pytest.raises(FileNotFoundError):
        mla_conditions.verify_mla_conditions(tmp_path)


tiny_sources = _tiny


def make_mla_graph(tiny_sources, history=5):
    # Generate only the attention subgraphs. No real headers or weight data needed.
    root, manifest, _, case, config = tiny_sources
    case.history_tokens = history
    sources = load_kimi3_sources(root, manifest)
    graph = kimi3._Graph(sources)
    config.update(
        num_attention_heads=96,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
    )
    phase = case.id + ".decode"
    graph.node(case.id, None, "test", "scenario")
    graph.node(phase, case.id, "decode", "phase")
    meta = graph.tensor(phase + ".metadata.addressing.out", [1], None, role="input")
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    indices = [*range(3, 92, 4), 92]
    kinds = [("MLA" if i in indices else "KDA", "MoE") for i in range(93)]
    entries = {}
    for i in indices:
        layer = graph.node(phase + f".layer.{i:03d}", phase, "layer", "layer_group", layers=[i])
        mla(graph, layer, x, meta, case.history_tokens, config, triton_mla=True)
        name = f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight"
        entries[name] = WeightEntry(name, (24576, 512), "BF16", 0, 25165824, "fixture")
    checkpoint = Checkpoint(
        entries, {"fixture": sources.snapshot.files[0]}, len(entries) * 25165824
    )
    ir = WorkloadIR(
        nodes=graph.nodes,
        tensors=list(graph.tensors.values()),
        storages=list(graph.storages.values()),
        dependencies=[],
    )

    return ir, case, config, kinds, checkpoint, graph.operation_specs


def test_mla_layer_proof_rejects_last_layer_and_cross_layer_damage(tiny_sources):
    ir, case, config, kinds, checkpoint, _ = make_mla_graph(tiny_sources)
    indices = [*range(3, 92, 4), 92]
    phase = case.id + ".decode"
    meta = phase + ".metadata.addressing.out"

    def check():
        return mla_conditions.verify_mla_layers(ir, case, config, kinds, checkpoint)

    assert [r["layer_index"] for r in check()] == indices
    prefix = phase + ".layer.092.attention."
    tensors = {t.id: t for t in ir.tensors}
    for name in ("cache_format", "cache_read", "query_format"):
        leaf = next(n for n in ir.nodes if n.id == prefix + name)
        assert leaf.support == "unsupported" and "Triton MLA" in leaf.unsupported_reason
    control = tensors[meta].consumers
    control.remove(prefix + "cache_append")
    with pytest.raises(ValueError, match="addressing"):
        check()
    control.append(prefix + "cache_append")
    tensors[prefix + "w_uv.out"].storage_id = "other"
    with pytest.raises(ValueError, match="alias"):
        check()
    tensors[prefix + "w_uv.out"].storage_id = tensors[prefix + "kv_b_weight"].storage_id
    for name in ("latent_kv.before", "latent_kv_write.out"):
        tensors[prefix + name].storage_id = tensors[
            phase + ".layer.091.attention." + name
        ].storage_id
    with pytest.raises(ValueError, match="shared across"):
        check()
