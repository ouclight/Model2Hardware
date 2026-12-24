"""F06-I01 isolates the opt-in v6 case and inherits the verified v5 chain."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from model2hardware import cli, hybrid_conditions, kimi3, weight_conditions
from model2hardware.contracts import Scenario
from model2hardware.runtime_profile import (
    CONV_PROFILE,
    DEFAULT_PROFILE,
    HYBRID_CASES,
    HYBRID_PLAN,
    HYBRID_PROFILE,
    HYBRID_PROFILE_SHA256,
    HYBRID_SCOPE,
    MLA_PROFILE,
    SEMANTICS_PROFILE,
    WEIGHTS_PLAN,
    WEIGHTS_PROFILE,
    load_runtime_baseline,
)
from model2hardware.scenarios import make_kimi3_decode_scenario


def scenario(path=HYBRID_PROFILE):
    return make_kimi3_decode_scenario(
        sources_root=Path("sources"), target_tokens_per_second=20, runtime_profile_path=path
    )


def test_hybrid_selection_and_inherited_scope():
    profile = load_runtime_baseline(HYBRID_PROFILE)
    base = load_runtime_baseline(WEIGHTS_PROFILE)
    assert profile.is_hybrid and profile.is_weights and profile.is_semantics
    assert not base.is_hybrid
    assert profile.as_dict() == json.loads(HYBRID_PROFILE.read_bytes())
    assert profile.sha256 == HYBRID_PROFILE_SHA256
    assert dict(profile.settings) == dict(base.settings) | HYBRID_CASES
    for bad in (
        replace(profile, sha256=base.sha256),
        replace(profile, settings=base.settings),
        replace(profile, profile_id=base.profile_id),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    case = scenario()
    assert case.analysis_plan == HYBRID_PLAN
    assert Scenario.model_validate_json(case.model_dump_json()) == case
    fields = case.formats_and_conditions
    before = scenario(WEIGHTS_PROFILE).formats_and_conditions
    assert set(fields) - set(before) == set(HYBRID_CASES) | {"hybrid_manifest_sha256"}
    for key in before.keys() - {"runtime_profile", "runtime_profile_sha256"}:
        assert fields[key] == before[key]
    assert fields["cache_block_size"].value is fields["state_pool_slots"].value is None
    assert fields["state_capacity_scope"].value == "active_request_payload_only"
    assert fields["hybrid_manifest_sha256"].value == hybrid_conditions.HYBRID_MANIFEST_SHA256
    assert {key: fields[key].value for key in HYBRID_CASES} == HYBRID_CASES
    evidence = case.evidence[-1]
    assert evidence.status == "conditional" and evidence.explanation == HYBRID_SCOPE
    assert "MLA 页号和长度读取" in HYBRID_SCOPE
    for name in ("hybrid_pool_sources.json", "addressing_sources.json"):
        assert any(name in line for line in evidence.assumptions)


@pytest.mark.parametrize(
    "other", [None, DEFAULT_PROFILE, CONV_PROFILE, MLA_PROFILE, SEMANTICS_PROFILE, WEIGHTS_PROFILE]
)
def test_cross_plan_rejected(other):
    for supplied, selected in [(other, HYBRID_PROFILE), (HYBRID_PROFILE, other)]:
        with pytest.raises(ValueError, match="supported KIMI baseline"):
            kimi3._check_scenario(
                scenario(supplied),
                Path("sources"),
                runtime_profile=load_runtime_baseline(selected) if selected else None,
            )


@pytest.mark.parametrize("key", [*HYBRID_CASES, "hybrid_manifest_sha256", "weight_manifest_sha256"])
def test_override_rejected(key):
    case = scenario()
    case.formats_and_conditions[key].value = "auto"
    with pytest.raises(ValueError, match="format overrides"):
        kimi3._check_scenario(
            case, Path("sources"), runtime_profile=load_runtime_baseline(HYBRID_PROFILE)
        )


@pytest.mark.parametrize(
    "fault",
    [
        *HYBRID_CASES,
        "missing",
        "extra",
        "v5",
        "duplicate",
        "digest",
        "cache_block_size",
        "state_pool_slots",
        "enable_prefix_caching",
        "tensor_parallel_size",
        "weight_read_case",
    ],
)
def test_reject_before_output(tmp_path, capsys, fault):
    raw = json.loads(HYBRID_PROFILE.read_bytes())
    settings = raw["settings"]
    if fault == "missing":
        del settings["addressing_case"]
    elif fault == "v5":
        raw["profile_id"] = load_runtime_baseline(WEIGHTS_PROFILE).profile_id
    elif fault not in {"duplicate", "digest"}:
        settings[fault] = {
            "cache_block_size": 5760,
            "state_pool_slots": 5,
            "enable_prefix_caching": True,
            "tensor_parallel_size": True,
        }.get(fault, "auto")
    path = tmp_path / "bad.json"
    payload = json.dumps(raw)
    if fault == "duplicate":
        payload = '{"settings":{},' + payload[1:]
    path.write_text(payload)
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


@pytest.mark.parametrize("attr", ["WEIGHTS_PROFILE", "HYBRID_MANIFEST"])
def test_pinned_overlay(monkeypatch, tmp_path, attr):
    path = tmp_path / "modified.json"
    path.write_bytes(getattr(hybrid_conditions, attr).read_bytes() + b" ")
    monkeypatch.setattr(hybrid_conditions, attr, path)
    with pytest.raises(ValueError, match="hash"):
        scenario()
    assert scenario(WEIGHTS_PROFILE).analysis_plan == WEIGHTS_PLAN


@pytest.mark.parametrize(
    "name",
    [
        "hybrid_pool_sources.json",
        "addressing_sources.json",
        "kv_cache_config_builder.py",
        "input_batch.py",
        "kimi3_weight_conditions.json",
        "marlin.cuh",
    ],
)
def test_receipts_and_actual_files_required(monkeypatch, name):
    original = weight_conditions._read_verified

    def missing(path, digest, size):
        if path.name == name:
            raise FileNotFoundError(name)
        return original(path, digest, size)

    monkeypatch.setattr(weight_conditions, "_read_verified", missing)
    with pytest.raises(FileNotFoundError, match=name):
        scenario()
    if name not in {"kimi3_weight_conditions.json", "marlin.cuh"}:
        assert scenario(WEIGHTS_PROFILE).analysis_plan == WEIGHTS_PLAN
