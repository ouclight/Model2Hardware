"""F05-I01 requires explicit, verified v5 selection and preserves previous profiles."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from model2hardware import cli, kimi3, weight_conditions
from model2hardware.contracts import Scenario
from model2hardware.runtime_profile import (
    CONV_PROFILE,
    DEFAULT_PROFILE,
    MLA_PROFILE,
    SEMANTICS_PLAN,
    SEMANTICS_PROFILE,
    WEIGHTS_CASES,
    WEIGHTS_PLAN,
    WEIGHTS_PROFILE,
    WEIGHTS_PROFILE_SHA256,
    WEIGHTS_SCOPE,
    load_runtime_baseline,
)
from model2hardware.scenarios import make_kimi3_decode_scenario


def scenario(path=WEIGHTS_PROFILE):
    return make_kimi3_decode_scenario(
        sources_root=Path("sources"), target_tokens_per_second=20, runtime_profile_path=path
    )


def test_weights_inherits_all_semantics():
    old = load_runtime_baseline(SEMANTICS_PROFILE)
    profile = load_runtime_baseline(WEIGHTS_PROFILE)
    assert not old.is_weights
    assert profile.is_weights and profile.is_semantics and profile.is_mla and profile.is_conv
    assert profile.sha256 == WEIGHTS_PROFILE_SHA256
    assert profile.as_dict() == json.loads(WEIGHTS_PROFILE.read_bytes())
    assert dict(profile.settings) == dict(old.settings) | WEIGHTS_CASES
    for bad in (
        replace(profile, sha256=old.sha256),
        replace(profile, settings=old.settings),
        replace(profile, profile_id=old.profile_id),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    case = scenario()
    assert case.analysis_plan == WEIGHTS_PLAN
    assert Scenario.model_validate_json(case.model_dump_json()) == case
    assert case.evidence[-1].status == "conditional"
    assert case.evidence[-1].explanation == WEIGHTS_SCOPE
    assert "每步必要权重读取" in case.evidence[-1].explanation
    before = scenario(SEMANTICS_PROFILE).formats_and_conditions
    after = case.formats_and_conditions
    assert set(after) - set(before) == set(WEIGHTS_CASES) | {"weight_manifest_sha256"}
    for key in before.keys() - {"runtime_profile", "runtime_profile_sha256"}:
        assert before[key] == after[key]
    assert after["runtime_profile_sha256"].value == profile.sha256
    assert after["weight_manifest_sha256"].value == weight_conditions.WEIGHTS_MANIFEST_SHA256
    assert {key: after[key].value for key in WEIGHTS_CASES} == WEIGHTS_CASES


@pytest.mark.parametrize(
    "other", [None, DEFAULT_PROFILE, CONV_PROFILE, MLA_PROFILE, SEMANTICS_PROFILE]
)
def test_cross_plan_rejected(other):
    for supplied, selected in [(other, WEIGHTS_PROFILE), (WEIGHTS_PROFILE, other)]:
        with pytest.raises(ValueError, match="supported KIMI baseline"):
            kimi3._check_scenario(
                scenario(supplied),
                Path("sources"),
                runtime_profile=load_runtime_baseline(selected) if selected else None,
            )


@pytest.mark.parametrize(
    "key", [*WEIGHTS_CASES, "weight_manifest_sha256", "semantics_manifest_sha256"]
)
def test_case_override_rejected(key):
    case = scenario()
    case.formats_and_conditions[key].value = "unverified"
    with pytest.raises(ValueError, match="format overrides"):
        kimi3._check_scenario(
            case, Path("sources"), runtime_profile=load_runtime_baseline(WEIGHTS_PROFILE)
        )


@pytest.mark.parametrize(
    "fault", [*WEIGHTS_CASES, "missing", "extra", "backend", "duplicate", "digest", "v4", "type"]
)
def test_invalid_profile_rejected_before_output(tmp_path, capsys, fault):
    raw = json.loads(WEIGHTS_PROFILE.read_bytes())
    settings = raw["settings"]
    if fault in WEIGHTS_CASES:
        settings[fault] = "auto"
    elif fault == "missing":
        del settings["weight_read_case"]
    elif fault == "extra":
        settings["repack_copy"] = False
    elif fault == "backend":
        settings["moe_backend"] = "auto"
    elif fault == "v4":
        raw["profile_id"] = load_runtime_baseline(SEMANTICS_PROFILE).profile_id
    elif fault == "type":
        settings["tensor_parallel_size"] = True
    path = tmp_path / "profile.json"
    payload = json.dumps(raw)
    if fault == "duplicate":
        payload = '{"profile_id":"other",' + payload[1:]
    path.write_text(payload)
    for command in ("scenario", "build-kimi3"):
        args = [
            command,
            "--runtime-profile",
            str(path),
            "--target-tokens-per-second",
            "20",
            "--output",
            str(tmp_path / "result.json"),
        ]
        if command == "build-kimi3":
            args.extend(["--nodes-csv", str(tmp_path / "result.csv")])
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("attr", ["WEIGHTS_MANIFEST", "SEMANTICS_PROFILE"])
def test_pinned_weight_case_and_base(monkeypatch, tmp_path, attr):
    path = tmp_path / "modified.json"
    path.write_bytes(getattr(weight_conditions, attr).read_bytes() + b" ")
    monkeypatch.setattr(weight_conditions, attr, path)
    with pytest.raises(ValueError, match="hash"):
        scenario()
    assert scenario(SEMANTICS_PROFILE).analysis_plan == SEMANTICS_PLAN


@pytest.mark.parametrize(
    "filename",
    [
        "expert_layout_sources.json",
        "expert_padding_sources.json",
        "marlin_native_sources.json",
        "ordinary_layout_sources.json",
        "mla_sources.json",
        "output_sources.json",
        "marlin_utils_fp4.py",
        "fused_moe_method_base.py",
        "marlin.cuh",
        "gate_linear.py",
        "mla_attention.py",
        "vocab_parallel_embedding.py",
    ],
)
def test_missing_source_isolated(monkeypatch, filename):
    original = weight_conditions._read_verified

    def missing(path, digest, size):
        if path.name == filename:
            raise FileNotFoundError(filename)
        return original(path, digest, size)

    monkeypatch.setattr(weight_conditions, "_read_verified", missing)
    with pytest.raises(FileNotFoundError, match=filename):
        scenario()
    assert scenario(SEMANTICS_PROFILE).analysis_plan == SEMANTICS_PLAN
