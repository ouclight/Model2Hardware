"""Opt-in F07-I01 profiles, condition receipts and cross-plan rejection."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from model2hardware import activation_conditions as ac
from model2hardware import cli, kimi3
from model2hardware.contracts import Scenario
from model2hardware.runtime_profile import (
    ACTIVATION_ACCESS_CASE,
    ACTIVATION_SCOPE,
    ACTIVATION_SPEC,
    HYBRID_PROFILE,
    load_runtime_baseline,
)
from model2hardware.scenarios import make_kimi3_decode_scenario

FUSED = Path("evals/m2/kimi3_runtime_activation_fused.json")
MATERIALIZED = Path("evals/m2/kimi3_runtime_activation_materialized.json")


def scenario(path):
    return make_kimi3_decode_scenario(
        sources_root=Path("sources"), target_tokens_per_second=20, runtime_profile_path=path
    )


@pytest.mark.parametrize(("path", "mode"), [(FUSED, "fused"), (MATERIALIZED, "materialized")])
def test_v7_identity(path, mode):
    profile = load_runtime_baseline(path)
    assert profile.activation.mode == mode
    assert profile.is_hybrid and profile.is_weights and profile.is_mla
    assert profile.as_dict() == json.loads(path.read_bytes())
    assert profile.profile_id == f"kimi3.decode.unsharded.activation_{mode}.v7"
    before = scenario(HYBRID_PROFILE)
    case = scenario(path)
    assert case.analysis_plan == f"kimi3.decode.vllm_0_34_0.latent_mla.activation_{mode}_v7"
    assert Scenario.model_validate_json(case.model_dump_json()) == case
    fields = case.formats_and_conditions
    assert set(fields) - set(before.formats_and_conditions) == {
        "activation_access_case",
        "mla_sigmoid_case",
        "activation_access_manifest_sha256",
    }
    assert fields["activation_access_manifest_sha256"].value == ac.ACTIVATION_MANIFEST_SHA256
    assert fields["activation_access_case"].value == ACTIVATION_ACCESS_CASE
    assert fields["mla_sigmoid_case"].value == mode
    assert fields["runtime_profile_sha256"].value == profile.sha256
    for key, item in before.formats_and_conditions.items():
        if key not in {"runtime_profile", "runtime_profile_sha256"}:
            assert fields[key] == item
    evidence = case.evidence[-1]
    assert evidence.status == "conditional" and evidence.reference == ACTIVATION_SPEC
    assert evidence.explanation == ACTIVATION_SCOPE
    assert "Attention 条件激活访问" in ACTIVATION_SCOPE and "临时峰值未知" in ACTIVATION_SCOPE
    assert evidence.assumptions[0] == f"MLA sigmoid = {mode}"
    assert any("mla_activation_sources.json" in item for item in evidence.assumptions)


@pytest.mark.parametrize("other", [MATERIALIZED, HYBRID_PROFILE])
def test_cross_plan(other):
    for left, right in [(FUSED, other), (other, FUSED)]:
        profile = load_runtime_baseline(right)
        old = load_runtime_baseline(left)
        for bad in (
            replace(profile, sha256=old.sha256),
            replace(profile, settings=old.settings),
            replace(profile, profile_id=old.profile_id),
        ):
            with pytest.raises(ValueError):
                bad.validate()
        with pytest.raises(ValueError, match="supported KIMI baseline"):
            kimi3._check_scenario(scenario(left), Path("sources"), runtime_profile=profile)


@pytest.mark.parametrize(
    "key",
    [
        "activation_access_manifest_sha256",
        "hybrid_manifest_sha256",
        "mla_sigmoid_case",
        "activation_access_case",
    ],
)
def test_tampered_scenario(key):
    case = scenario(FUSED)
    case.formats_and_conditions[key].value = "auto"
    with pytest.raises(ValueError, match="format overrides"):
        kimi3._check_scenario(case, Path("sources"), runtime_profile=load_runtime_baseline(FUSED))


@pytest.mark.parametrize(
    "fault", ["mode", "missing", "extra", "type", "duplicate", "whitespace", "id"]
)
def test_invalid_cli(tmp_path, capsys, fault):
    data = json.loads(FUSED.read_bytes())
    settings = data["settings"]
    if fault == "mode":
        settings["mla_sigmoid_case"] = "materialized"
    elif fault == "missing":
        del settings["activation_access_case"]
    elif fault == "extra":
        settings["unknown"] = 1
    elif fault == "type":
        settings["tensor_parallel_size"] = True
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
        "kimi3_runtime_hybrid.json",
        "kimi3_activation_access_conditions.json",
        "mla_activation_sources.json",
        "fused_qk_rmsnorm.py",
        "linear.py",
        "vllm_c.py",
        "base_config.py",
    ],
)
def test_required_sources_isolated(monkeypatch, name):
    original = ac._read_verified

    def missing(path, digest, size):
        if path.name == name:
            raise FileNotFoundError(name)
        return original(path, digest, size)

    monkeypatch.setattr(ac, "_read_verified", missing)
    for profile in (FUSED, MATERIALIZED):
        with pytest.raises(FileNotFoundError, match=name):
            scenario(profile)
    assert scenario(HYBRID_PROFILE).analysis_plan.endswith("_v6")


@pytest.mark.parametrize("fault", ["digest", "parent", "revision", "conflict", "length", "lines"])
def test_source_drift(monkeypatch, fault):
    original = ac._read_verified

    def drift(path, digest, size):
        if fault == "digest" and path == ac.ACTIVATION_MANIFEST:
            return original(path, "0" * 64, size)
        raw = original(path, digest, size)
        if path == ac.ACTIVATION_MANIFEST:
            obj = json.loads(raw)
            if fault == "parent":
                obj["base_conditions_sha256"] = "0" * 64
            if fault == "lines":
                next(iter(obj["proofs"].values()))["B"] = [[1, 999999]]
            return json.dumps(obj).encode()
        if path.name == "kda_producer_sources.json":
            obj = json.loads(raw)
            if fault == "revision":
                obj["runtime_commit"] = "main"
            if fault == "conflict":
                obj["files"][0]["sha256"] = "0" * 64
            return json.dumps(obj).encode()
        if path.name == "fused_qk_rmsnorm.py" and fault == "length":
            return raw[:-1]
        return raw

    monkeypatch.setattr(ac, "_read_verified", drift)
    with pytest.raises(ValueError):
        scenario(FUSED)
