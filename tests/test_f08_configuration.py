"""F08-I01 explicitly selected plans and their inherited evidence."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from model2hardware import cli, kimi3, weight_conditions
from model2hardware import counts_conditions as cc
from model2hardware.contracts import Scenario
from model2hardware.runtime_profile import (
    ACTIVATION_SPEC,
    COUNTS_CASE,
    COUNTS_SCOPE,
    COUNTS_SPEC,
    CountsProfile,
    load_runtime_baseline,
)
from model2hardware.scenarios import make_kimi3_decode_scenario

MODES = ("fused", "materialized")
V7 = {mode: Path(f"evals/m2/kimi3_runtime_activation_{mode}.json") for mode in MODES}
V8 = {mode: Path(f"evals/m2/kimi3_runtime_counts_{mode}.json") for mode in MODES}


def scenario(path):
    return make_kimi3_decode_scenario(
        sources_root=Path("sources"),
        runtime_profile_path=path,
        history_tokens=123,
        target_tokens_per_second=37,
    )


@pytest.mark.parametrize("mode", MODES)
def test_counts_identity_and_inheritance(mode):
    profile = load_runtime_baseline(V8[mode])
    base = load_runtime_baseline(V7[mode])
    assert profile.profile_id == f"kimi3.decode.unsharded.counts_{mode}.v8"
    assert isinstance(profile.activation, CountsProfile)
    assert not isinstance(base.activation, CountsProfile)
    assert profile.activation.mode == mode
    assert profile.is_hybrid and profile.is_weights and profile.is_mla
    assert dict(profile.settings) == dict(base.settings, operator_count_case=COUNTS_CASE)
    assert profile.as_dict() == json.loads(V8[mode].read_bytes())
    case = scenario(V8[mode])
    before = scenario(V7[mode])
    assert Scenario.model_validate_json(case.model_dump_json()) == case
    assert case.analysis_plan == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8"
    assert (case.history_tokens, case.target_tokens_per_second) == (123, 37)
    fields = case.formats_and_conditions
    assert set(fields) - set(before.formats_and_conditions) == {
        "operator_count_case",
        "counts_manifest_sha256",
    }
    for name, field in before.formats_and_conditions.items():
        if name not in {"runtime_profile", "runtime_profile_sha256"}:
            assert fields[name] == field
    assert fields["runtime_profile_sha256"].value == profile.sha256
    assert fields["operator_count_case"].value == COUNTS_CASE
    assert fields["counts_manifest_sha256"].value == cc.COUNTS_MANIFEST_SHA256
    assert case.evidence[-2].reference == before.evidence[-1].reference == ACTIVATION_SPEC
    item = case.evidence[-1]
    assert (
        item.status == "conditional"
        and item.reference == COUNTS_SPEC
        and item.explanation == COUNTS_SCOPE
    )
    assert any(base.sha256 in line for line in item.assumptions)
    assert any("expert_compute_sources.json" in line for line in item.assumptions)


@pytest.mark.parametrize("other", [V8["materialized"], *V7.values()])
def test_cross_plan(other):
    a, b = load_runtime_baseline(V8["fused"]), load_runtime_baseline(other)
    for left, right in ((a, b), (b, a)):
        for key in ("sha256", "profile_id", "settings"):
            with pytest.raises(ValueError):
                replace(left, **{key: getattr(right, key)}).validate()
    with pytest.raises(ValueError, match="supported KIMI baseline"):
        kimi3._check_scenario(scenario(other), Path("sources"), runtime_profile=a)


@pytest.mark.parametrize(
    "key",
    [
        "operator_count_case",
        "counts_manifest_sha256",
        "mla_sigmoid_case",
        "activation_access_manifest_sha256",
    ],
)
def test_override_rejected(key):
    path = V8["fused"]
    case = scenario(path)
    case.formats_and_conditions[key].value = "auto"
    with pytest.raises(ValueError, match="format overrides"):
        kimi3._check_scenario(case, Path("sources"), runtime_profile=load_runtime_baseline(path))


@pytest.mark.parametrize(
    "fault", ["mode", "missing", "extra", "type", "case", "duplicate", "whitespace", "id"]
)
def test_invalid_profiles_fail_closed(tmp_path, capsys, fault):
    data = json.loads(V8["fused"].read_bytes())
    settings = data["settings"]
    if fault == "mode":
        settings["mla_sigmoid_case"] = "materialized"
    elif fault == "missing":
        del settings["operator_count_case"]
    elif fault == "extra":
        settings["unknown"] = 1
    elif fault == "type":
        settings["tensor_parallel_size"] = True
    elif fault == "case":
        settings["operator_count_case"] = "auto"
    elif fault == "id":
        data["profile_id"] = []
    raw = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if fault == "duplicate":
        raw = '{"settings": {},' + raw[1:]
    if fault == "whitespace":
        raw += " "
    path = tmp_path / "bad.json"
    path.write_text(raw)
    for command in ("scenario", "build-kimi3"):
        args = [
            command,
            "--runtime-profile",
            str(path),
            "--target-tokens-per-second",
            "20",
            "--output",
            str(tmp_path / "out.json"),
        ]
        if command == "build-kimi3":
            args.extend(["--nodes-csv", str(tmp_path / "out.csv")])
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "name",
    [
        "kimi3_counts_conditions.json",
        *(p.name for p in V7.values()),
        "expert_compute_sources.json",
        "marlin_mma.h",
        "dequant.h",
    ],
)
def test_pinned_bytes_and_isolation(monkeypatch, name):
    original = cc._read_verified

    def drift(path, digest, size):
        return original(path, "0" * 64 if path.name == name else digest, size)

    monkeypatch.setattr(cc, "_read_verified", drift)
    monkeypatch.setattr(weight_conditions, "_read_verified", drift)
    for mode in MODES:
        with pytest.raises(ValueError):
            scenario(V8[mode])
        assert scenario(V7[mode]).analysis_plan.endswith("_v7")
