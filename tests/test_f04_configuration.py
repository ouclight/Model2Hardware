"""F04-I01 profile, plan isolation, provenance and refusal before output."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from model2hardware import cli, kimi3, semantics_conditions
from model2hardware.contracts import Scenario
from model2hardware.runtime_profile import (
    CONV_PROFILE,
    DEFAULT_PROFILE,
    MLA_PLAN,
    MLA_PROFILE,
    SEMANTICS_CASES,
    SEMANTICS_PLAN,
    SEMANTICS_PROFILE,
    SEMANTICS_PROFILE_SHA256,
    SEMANTICS_SCOPE,
    load_runtime_baseline,
)
from model2hardware.scenarios import make_kimi3_decode_scenario


def scenario(path=SEMANTICS_PROFILE):
    return make_kimi3_decode_scenario(
        sources_root=Path("sources"), target_tokens_per_second=20, runtime_profile_path=path
    )


def test_inherited_conditions_and_distinct_plan():
    old = load_runtime_baseline(MLA_PROFILE)
    profile = load_runtime_baseline(SEMANTICS_PROFILE)
    assert profile.is_mla and profile.is_conv and profile.is_semantics
    assert not old.is_semantics
    assert dict(profile.settings) == {**dict(old.settings), **SEMANTICS_CASES}
    assert profile.sha256 == SEMANTICS_PROFILE_SHA256
    assert profile.as_dict() == json.loads(SEMANTICS_PROFILE.read_bytes())
    with pytest.raises(ValueError):
        replace(profile, sha256=old.sha256).validate()
    with pytest.raises(ValueError):
        replace(profile, settings=old.settings).validate()
    case = scenario()
    assert case.analysis_plan == SEMANTICS_PLAN
    assert Scenario.model_validate_json(case.model_dump_json()) == case
    assert case.evidence[-1].status == "conditional"
    assert case.evidence[-1].explanation == SEMANTICS_SCOPE
    assert any(
        "675c59878aa2280b31f722aaf42b825fcee21de8" in a for a in case.evidence[-1].assumptions
    )
    values = {k: v.value for k, v in case.formats_and_conditions.items()}
    for key, item in scenario(MLA_PROFILE).formats_and_conditions.items():
        if key not in {"runtime_profile", "runtime_profile_sha256"}:
            assert case.formats_and_conditions[key] == item
    assert values["runtime_profile_sha256"] == profile.sha256
    assert values["semantics_manifest_sha256"] == semantics_conditions.SEMANTICS_MANIFEST_SHA256
    assert values["compute_dtype"] is values["cache_block_size"] is None
    assert {k: values[k] for k in SEMANTICS_CASES} == SEMANTICS_CASES


@pytest.mark.parametrize("other", [None, DEFAULT_PROFILE, CONV_PROFILE, MLA_PROFILE])
def test_cross_plan_rejected(other):
    for supplied, selected in [(other, SEMANTICS_PROFILE), (SEMANTICS_PROFILE, other)]:
        with pytest.raises(ValueError, match="supported KIMI baseline"):
            kimi3._check_scenario(
                scenario(supplied),
                Path("sources"),
                runtime_profile=load_runtime_baseline(selected) if selected else None,
            )


@pytest.mark.parametrize(
    "field",
    [
        *SEMANTICS_CASES,
        "semantics_manifest_sha256",
        "mla_case_manifest_sha256",
        "case_manifest_sha256",
    ],
)
def test_override_rejected(field):
    case = scenario()
    case.formats_and_conditions[field].value = "unapproved"
    with pytest.raises(ValueError, match="format overrides"):
        kimi3._check_scenario(
            case, Path("sources"), runtime_profile=load_runtime_baseline(SEMANTICS_PROFILE)
        )


@pytest.mark.parametrize(
    "fault", [*SEMANTICS_CASES, "missing", "backend", "extra", "old", "digest", "duplicate", "type"]
)
def test_invalid_cli_input_leaves_no_results(tmp_path, capsys, fault):
    profile = json.loads(SEMANTICS_PROFILE.read_bytes())
    settings = profile["settings"]
    if fault in SEMANTICS_CASES:
        settings[fault] = "auto"
    elif fault == "missing":
        del settings["routing_case"]
    elif fault == "backend":
        settings["mla_attention_backend"] = "FLASHINFER_MLA"
    elif fault == "extra":
        settings["head_dtype"] = "float32"
    elif fault == "old":
        profile["profile_id"] = load_runtime_baseline(MLA_PROFILE).profile_id
    elif fault == "type":
        settings["tensor_parallel_size"] = True
    path = tmp_path / "bad.json"
    payload = json.dumps(profile)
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
            str(tmp_path / "output.json"),
        ]
        if command == "build-kimi3":
            args.extend(["--nodes-csv", str(tmp_path / "nodes.csv")])
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("attr", ["SEMANTICS_MANIFEST", "MLA_PROFILE"])
def test_pinned_base_and_case(monkeypatch, tmp_path, attr):
    path = tmp_path / "modified.json"
    path.write_bytes(getattr(semantics_conditions, attr).read_bytes() + b" ")
    monkeypatch.setattr(semantics_conditions, attr, path)
    with pytest.raises(ValueError, match="hash"):
        scenario()
    assert scenario(MLA_PROFILE).analysis_plan == MLA_PLAN


@pytest.mark.parametrize(
    "filename",
    [
        "output_sources.json",
        "gumbel.py",
        "standard.py",
        "triton.txt",
        "torch_bindings.cpp",
        "moeTopKFuncs.cuh",
        "kda.py",
    ],
)
def test_missing_source_rejected(monkeypatch, filename):
    original = semantics_conditions._read_verified

    def missing(path, digest, size):
        if path.name == filename:
            raise FileNotFoundError(filename)
        return original(path, digest, size)

    monkeypatch.setattr(semantics_conditions, "_read_verified", missing)
    with pytest.raises(FileNotFoundError, match=filename):
        scenario()
    assert scenario(MLA_PROFILE).analysis_plan == MLA_PLAN
