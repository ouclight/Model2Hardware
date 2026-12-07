"""RI explicit profile, plan isolation and conservative partial integration."""

import hashlib
import json
import subprocess
import sys

import pytest
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_runtime_baseline import baseline_sources as _baseline_sources_fixture

from model2hardware import cli, scenarios, snapshots
from model2hardware.contracts import Artifact, KnownText, Scenario
from model2hardware.kimi3 import _check_scenario, build_kimi3_decode
from model2hardware.runtime_baseline import audit_kimi3_baseline
from model2hardware.runtime_profile import (
    DEFAULT_PROFILE,
    KDA_ANALYSIS_PLAN,
    KDA_INTEGRATION_SCOPE,
    load_runtime_baseline,
)

tiny_sources = _tiny_sources_fixture
baseline_sources = _baseline_sources_fixture


def selected(fixture, path=DEFAULT_PROFILE, history=5, rate=20.0):
    return scenarios.make_kimi3_decode_scenario(
        sources_root=fixture[0],
        target_tokens_per_second=rate,
        history_tokens=history,
        runtime_profile_path=path,
    )


def selected_build(fixture, scenario=None, path=DEFAULT_PROFILE):
    return build_kimi3_decode(
        selected(fixture, path) if scenario is None else scenario,
        sources_root=fixture[0],
        manifest_path=fixture[1],
        runtime_profile_path=path,
    )


def test_exact_normalized_conditions_and_no_inferred_formats(baseline_sources):
    scenario = selected(baseline_sources)
    expected = {
        "mla_cache_representation": "latent_kv",
        "mla_cache_dtype": "bfloat16",
        "kda_state_dtype": None,
        "compute_dtype": None,
        "accumulation_dtype": None,
        "quantization_materialization": None,
        "parallelism": "TP=PP=DP=DCP=PCP=1;EP=SP=false",
        "tensor_parallel_size": "1",
        "pipeline_parallel_size": "1",
        "data_parallel_size": "1",
        "decode_context_parallel_size": "1",
        "prefill_context_parallel_size": "1",
        "enable_expert_parallel": "false",
        "enable_sequence_parallel": "false",
        "decode_backend": "auto",
        "model_dtype": "bfloat16",
        "expert_quantization": "compressed-tensors/mxfp4-pack-quantized",
        "expert_weight_bits": "4",
        "expert_group_size": "32",
        "expert_scale_bits": "8",
        "kda_decode_backend": "triton",
        "speculative_config": "disabled",
        "num_spec": "0",
        "kda_spec_decode_backend": "native",
        "kda_prefill_backend": "triton",
        "kda_conv_state_dtype": "bfloat16",
        "kda_recurrent_state_dtype": "float32",
        "kda_conv_state_layout": "SD",
        "special_parameter_dtype_policy": "source_explicit_fp32",
        "compute_dtype_policy": "per_operator_evidence",
        "accumulation_dtype_policy": "per_operator_evidence",
        "enable_prefix_caching": "false",
        "mamba_cache_mode": "none",
        "use_kda_recoverssm": "false",
        "use_replayssm": "false",
        "weight_residency": "one_unsharded_text_copy_all_experts",
        "weight_offload": "none",
        "state_capacity_scope": "active_request_payload_only",
        "logical_access_policy": "once_per_verified_fused_boundary",
        "mla_attention_backend": None,
        "moe_backend": None,
        "cache_block_size": None,
        "state_pool_slots": None,
        "state_index_dtype": None,
        "runtime_profile": "kimi3.decode.unsharded.bf16_kda_fp32.v1",
        "runtime_profile_model_commit": "c7945ea0e737dcaddd22c68ddb7639b1407c081c",
        "runtime_profile_runtime_commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
        "runtime_profile_sha256": hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
        "kda_state_slot_policy": "valid_positive_active_slot",
    }
    assert {k: v.value for k, v in scenario.formats_and_conditions.items()} == expected
    assert all(
        bool(v.reason) == (v.value is None) for v in scenario.formats_and_conditions.values()
    )
    assert scenario.analysis_plan == KDA_ANALYSIS_PLAN
    assert scenario.id == baseline_sources[3].id
    assert Scenario.model_validate_json(scenario.model_dump_json()) == scenario
    assert KDA_INTEGRATION_SCOPE in scenario.evidence[-1].assumptions


@pytest.mark.parametrize(
    "change",
    [
        "missing_profile",
        "old_with_profile",
        "unknown_plan",
        "old_with_new_conditions",
        "new_with_old_conditions",
    ],
)
def test_plan_profile_mismatches_fail_before_source_loading(baseline_sources, monkeypatch, change):
    new = selected(baseline_sources)
    old = baseline_sources[3]
    path = DEFAULT_PROFILE
    candidate = new
    if change == "missing_profile":
        path = None
    elif change == "old_with_profile":
        candidate = old
    elif change == "unknown_plan":
        new.analysis_plan = "unknown.plan"
    elif change == "old_with_new_conditions":
        new.analysis_plan = old.analysis_plan
        path = None
    else:
        new.formats_and_conditions = old.formats_and_conditions

    def forbidden(*args, **kwargs):
        pytest.fail("invalid plan must fail before building/loading all sources")

    monkeypatch.setattr("model2hardware.kimi3.load_kimi3_sources", forbidden)
    with pytest.raises(ValueError):
        selected_build(baseline_sources, candidate, path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("kda_conv_state_dtype", "float32"),
        ("kda_recurrent_state_dtype", "bfloat16"),
        ("parallelism", "TP=2"),
        ("tensor_parallel_size", "2"),
        ("speculative_config", None),
        ("state_index_dtype", "int64"),
        ("model_dtype", "BF16"),
        ("runtime_profile_sha256", "0" * 64),
        ("runtime_profile_model_commit", "0" * 40),
        ("runtime_profile_runtime_commit", "0" * 40),
        ("runtime_profile", "wrong"),
        ("kda_state_slot_policy", "any_slot"),
        ("cache_dtype", "bfloat16"),
    ],
)
def test_condition_overrides_and_aliases_rejected(baseline_sources, key, value):
    scenario = selected(baseline_sources)
    scenario.formats_and_conditions[key] = KnownText(
        value=value, reason="unverified" if value is None else None
    )
    with pytest.raises(ValueError, match="format overrides"):
        selected_build(baseline_sources, scenario)


def test_missing_condition_and_blank_reason_rejected(baseline_sources):
    scenario = selected(baseline_sources)
    del scenario.formats_and_conditions["compute_dtype"]
    with pytest.raises(ValueError):
        selected_build(baseline_sources, scenario)
    scenario = selected(baseline_sources)
    scenario.formats_and_conditions["state_pool_slots"].reason = " "
    with pytest.raises(ValueError):
        selected_build(baseline_sources, scenario)


def test_revalidate_canonical_reasons_without_parsing_prose(baseline_sources):
    scenario = selected(baseline_sources)
    scenario.formats_and_conditions["state_pool_slots"].reason = "Arbitrary free text"
    result = _check_scenario(scenario, baseline_sources[0], runtime_profile=load_runtime_baseline())
    assert result == selected(baseline_sources)
    assert scenario.formats_and_conditions["state_pool_slots"].reason == "Arbitrary free text"
    assert (
        _check_scenario(result, baseline_sources[0], runtime_profile=load_runtime_baseline())
        == result
    )


def test_hash_is_raw_bytes_and_old_scenario_cannot_reuse_changed_profile(
    baseline_sources, tmp_path
):
    compact = tmp_path / "compact.json"
    raw = json.dumps(json.loads(DEFAULT_PROFILE.read_bytes()), separators=(",", ":")).encode()
    compact.write_bytes(raw)
    original = selected(baseline_sources)
    other = selected(baseline_sources, compact)
    assert (
        other.formats_and_conditions["runtime_profile_sha256"].value
        == hashlib.sha256(raw).hexdigest()
    )
    assert other != original
    assert load_runtime_baseline(compact).settings == load_runtime_baseline().settings
    with pytest.raises(ValueError, match="format overrides"):
        selected_build(baseline_sources, original, compact)


@pytest.mark.parametrize(
    "raw",
    [b"", b"\xff", b"{}", b"null", b"[]", b'{"settings":{"x":1,"x":1}}', b" " * (16 * 1024 + 1)],
)
def test_profile_invalid_bytes_no_fallback(baseline_sources, tmp_path, raw):
    path = tmp_path / "invalid.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        selected(baseline_sources, path)


@pytest.mark.parametrize("identity", ["profile_id", "model_commit", "runtime_commit"])
def test_profile_identity_rejected(baseline_sources, tmp_path, identity):
    payload = json.loads(DEFAULT_PROFILE.read_bytes())
    payload[identity] = "wrong"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="identity"):
        selected(baseline_sources, path)


@pytest.mark.parametrize("name", snapshots.BASELINE_RUNTIME_FILES)
def test_new_inventory_evidence_must_exist_and_match(baseline_sources, name):
    root, manifest, paths, _, _ = baseline_sources
    path = paths["runtime/" + name]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned evidence"):
        selected_build(baseline_sources)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        selected_build(baseline_sources)
    # Old product inventory does not acquire a dependency on these extra files.
    assert len(snapshots.load_kimi3_sources(root, manifest).snapshot.code_sources[0].files) == 8


def test_partial_integration_preserves_arithmetic_and_legacy(baseline_sources):
    legacy = build(baseline_sources)
    new = selected_build(baseline_sources)
    assert new.semantic_coverage == "not_verified" and new.analysis.completeness == "partial"
    assert legacy.analysis.formula_version == "m2-resource-1"
    assert new.analysis.formula_version == "m2-resource-2-kda-baseline"
    assert new.runtime_bindings == [] and new.device_recommendation.status == "unavailable"
    assert len(new.snapshot.code_sources[0].files) == 11
    assert new.snapshot.code_sources[0].files[:8] == legacy.snapshot.code_sources[0].files
    assert [f.path for f in new.snapshot.code_sources[0].files[8:]] == list(
        snapshots.BASELINE_RUNTIME_FILES
    )
    for left, right in zip(new.ir.tensors, legacy.ir.tensors, strict=True):
        # Only KDA state storage format/evidence may change, never logical fields.
        assert left.model_dump(exclude={"stored_shape", "storage_dtype", "evidence"}) == (
            right.model_dump(exclude={"stored_shape", "storage_dtype", "evidence"})
        )
        if left.role not in {"state_input", "state_output"} or ".latent_kv" in left.id:
            assert left == right
    assert [(n.id, n.parent_id, n.operator, n.support) for n in new.ir.nodes] == [
        (n.id, n.parent_id, n.operator, n.support) for n in legacy.ir.nodes
    ]
    for left, right in zip(new.ir.storages, legacy.ir.storages, strict=True):
        assert (left.id, left.category) == (right.id, right.category)
        if not left.id.endswith(
            (".conv_history.storage", ".recurrent.storage", ".runtime.decode_weight")
        ):
            assert left == right
    for left, right in zip(new.analysis.metrics, legacy.analysis.metrics, strict=True):
        # Compare all numerical fields but allow more accurate selected-condition prose.
        def numeric(row):
            return (
                row.node_id,
                row.name,
                row.precision,
                row.metric.value,
                row.metric.known_subtotal,
                row.metric.status,
                row.metric.unit,
                row.metric.formula_ref,
            )

        if left.name in {"macs", "flops", "special_operations"}:
            assert numeric(left) == numeric(right)
    assert new.ir.nodes[0].evidence[-1].explanation == KDA_INTEGRATION_SCOPE
    assert "未指定 Decode/spec backend" not in new.model_dump_json()
    assert "尚未选择" not in new.model_dump_json()
    assert new == selected_build(baseline_sources)
    assert Artifact.model_validate_json(new.model_dump_json()) == new
    assert legacy == build(baseline_sources)  # New build must not mutate/cache old inputs.
    with pytest.raises(ValueError, match="inventory"):
        audit_kimi3_baseline(
            new, sources_root=baseline_sources[0], manifest_path=baseline_sources[1]
        )


@pytest.mark.parametrize("command", ["scenario", "build-kimi3"])
def test_cli_reads_profile_once_even_when_file_changes(
    baseline_sources, tmp_path, monkeypatch, capsys, command
):
    profile = tmp_path / "profile.json"
    original = DEFAULT_PROFILE.read_bytes()
    profile.write_bytes(original)
    calls = []
    loader = cli.load_runtime_baseline

    def load_once(path):
        calls.append(path)
        result = loader(path)
        path.write_bytes(b"changed after verified read")
        return result

    monkeypatch.setattr(cli, "load_runtime_baseline", load_once)
    output = tmp_path / "result.json"
    args = [
        command,
        "--target-tokens-per-second",
        "20",
        "--history-tokens",
        "5",
        "--sources-root",
        str(baseline_sources[0]),
        "--runtime-profile",
        str(profile),
        "--output",
        str(output),
    ]
    if command == "build-kimi3":
        args += ["--manifest", str(baseline_sources[1])]
    assert cli.main(args) == 0
    assert calls == [profile]
    payload = json.loads(output.read_bytes())
    scenario = payload["scenario"] if command == "build-kimi3" else payload
    assert (
        scenario["formats_and_conditions"]["runtime_profile_sha256"]["value"]
        == hashlib.sha256(original).hexdigest()
    )
    if command == "build-kimi3":
        assert cli.main(["validate", str(output)]) == 0
        assert '"scope": "structure_only"' in capsys.readouterr().out


@pytest.mark.parametrize("command", ["scenario", "build-kimi3"])
@pytest.mark.parametrize(
    "kind,code,error",
    [("missing", 3, "io_error"), ("invalid", 2, "invalid_input"), ("directory", 3, "io_error")],
)
def test_cli_profile_errors_no_output(
    baseline_sources, tmp_path, capsys, command, kind, code, error
):
    path = tmp_path / "bad.json"
    if kind == "invalid":
        path.write_bytes(b"{}")
    elif kind == "directory":
        path.mkdir()
    output = tmp_path / "never.json"
    assert (
        cli.main(
            [
                command,
                "--target-tokens-per-second",
                "20",
                "--sources-root",
                str(baseline_sources[0]),
                "--runtime-profile",
                str(path),
                "--output",
                str(output),
            ]
        )
        == code
    )
    assert json.loads(capsys.readouterr().err) == {"error": error}
    assert not output.exists()


@pytest.mark.parametrize("command", ["scenario", "build-kimi3"])
def test_cli_missing_profile_argument(capsys, command):
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--target-tokens-per-second", "20", "--runtime-profile"])
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().err) == {"error": "invalid_arguments"}


def test_generated_artifact_size_limit_before_any_output(
    baseline_sources, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "MAX_INPUT_BYTES", 100)
    output, csv = tmp_path / "never.json", tmp_path / "never.csv"
    assert (
        cli.main(
            [
                "build-kimi3",
                "--target-tokens-per-second",
                "20",
                "--sources-root",
                str(baseline_sources[0]),
                "--manifest",
                str(baseline_sources[1]),
                "--runtime-profile",
                str(DEFAULT_PROFILE),
                "--output",
                str(output),
                "--nodes-csv",
                str(csv),
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert not output.exists() and not csv.exists()


def test_schema_unchanged_from_m1_golden():
    # Fixed digest from pre-integration M1 schema, not calculated by the new path.
    raw = cli.json_text(Artifact.model_json_schema()).encode()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "ac38a9fc7b3ec6983f215d86d657f1e0ec8c8afdce5b7974be0c4ec83462d726"
    )


@pytest.mark.parametrize("history", [0, 8191])
def test_new_plan_history_boundaries_and_required_rate(baseline_sources, history):
    scenario = selected(baseline_sources, history=history, rate=10.125)
    artifact = selected_build(baseline_sources, scenario)
    assert artifact.scenario.history_tokens == history
    assert artifact.scenario.target_tokens_per_second == 10.125
    state = next(t for t in artifact.ir.tensors if t.id.endswith("attention.recurrent.before"))
    assert state.shape.value == [1, 2, 4, 4]


def test_profile_exact_byte_limit_is_accepted(baseline_sources, tmp_path):
    raw = DEFAULT_PROFILE.read_bytes()
    path = tmp_path / "profile.json"
    path.write_bytes(raw + b" " * (16 * 1024 - len(raw)))
    scenario = selected(baseline_sources, path)
    assert (
        scenario.formats_and_conditions["runtime_profile_sha256"].value
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )


def test_no_profile_does_not_read_default_profile(baseline_sources, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("legacy path must not discover a profile implicitly")

    monkeypatch.setattr(scenarios, "load_runtime_baseline", forbidden)
    monkeypatch.setattr("model2hardware.kimi3.load_runtime_baseline", forbidden)
    original = baseline_sources[3]
    assert selected(baseline_sources, path=None) == original
    assert build(baseline_sources).scenario == original


def test_public_builder_reads_profile_once(baseline_sources, monkeypatch):
    scenario = selected(baseline_sources)
    calls = []

    def loader(path):
        calls.append(path)
        return load_runtime_baseline(path)

    monkeypatch.setattr("model2hardware.kimi3.load_runtime_baseline", loader)
    selected_build(baseline_sources, scenario)
    assert calls == [DEFAULT_PROFILE]


def test_new_cli_determinism_and_refuses_different_or_link_output(
    baseline_sources, tmp_path, capsys
):
    output = tmp_path / "scenario.json"
    args = [
        "scenario",
        "--target-tokens-per-second",
        "20",
        "--sources-root",
        str(baseline_sources[0]),
        "--runtime-profile",
        str(DEFAULT_PROFILE),
        "--output",
        str(output),
    ]
    assert cli.main(args) == 0
    raw = output.read_bytes()
    assert cli.main(args) == 0 and output.read_bytes() == raw
    other = tmp_path / "other.json"
    other.write_bytes(raw)
    output.unlink()
    output.symlink_to(other)
    assert cli.main(args) == 3
    assert other.read_bytes() == raw
    output.unlink()
    output.write_bytes(b"existing user file")
    assert cli.main(args) == 3
    assert output.read_bytes() == b"existing user file"
    assert capsys.readouterr().err.count('"io_error"') == 2


@pytest.mark.parametrize("module", ["runtime_profile", "scenarios", "runtime_baseline", "kimi3"])
def test_fresh_imports_have_no_cycles(module):
    subprocess.run([sys.executable, "-c", f"import model2hardware.{module}"], check=True)
