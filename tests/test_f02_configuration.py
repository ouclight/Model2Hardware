"""F02-A configuration isolation, source pins and C5 resource compatibility."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_kimi3 import tiny_sources as _tiny
from test_runtime_baseline import baseline_sources as _baseline
from test_runtime_integration import selected, selected_build

from model2hardware import cli, conv_conditions, kimi3
from model2hardware.runtime_baseline import audit_kimi3_baseline
from model2hardware.runtime_profile import (
    CONV_PLAN,
    CONV_PROFILE,
    CONV_PROFILE_ID,
    CONV_SCOPE,
    DEFAULT_PROFILE,
    load_runtime_baseline,
)
from model2hardware.snapshots import DEFAULT_MANIFEST

tiny_sources = _tiny
baseline_sources = _baseline


def test_versions_and_pinned_sources():
    old = load_runtime_baseline()
    new = load_runtime_baseline(CONV_PROFILE)
    assert new.as_dict() == json.loads(CONV_PROFILE.read_bytes())
    assert new.profile_id == CONV_PROFILE_ID and new.is_conv and not old.is_conv
    cases = conv_conditions.case_definitions()
    assert cases["base_profile_sha256"] == old.sha256
    assert new.sha256 == hashlib.sha256(CONV_PROFILE.read_bytes()).hexdigest()
    assert dict(new.settings) == {
        **dict(old.settings),
        "state_index_dtype": "int32",
        "moe_backend": "marlin",
        "activation_case": "k3_f01_eager_marlin_v1",
        "index_case": "v1_gpu_non_align_decode_v1",
    }
    conv_conditions.verify_case_sources(Path("sources"), DEFAULT_MANIFEST)


@pytest.mark.parametrize(
    "key,value",
    [
        ("moe_backend", None),
        ("moe_backend", "auto"),
        ("activation_case", "other"),
        ("index_case", None),
        ("state_index_dtype", "int64"),
        ("tensor_parallel_size", True),
        ("enable_expert_parallel", 0),
        ("kda_decode_backend", "auto"),
        ("unknown", "value"),
    ],
)
def test_fail_closed_cli(tmp_path, key, value, capsys):
    d = json.loads(CONV_PROFILE.read_bytes())
    d["settings"][key] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(d))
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
            args += ["--nodes-csv", str(tmp_path / "out.csv")]
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("change", ["missing", "v1_id", "unknown_id", "v1_settings", "commit"])
def test_profile_mixup(tmp_path, change):
    d = json.loads(CONV_PROFILE.read_bytes())
    old = json.loads(DEFAULT_PROFILE.read_bytes())
    if change == "missing":
        del d["settings"]["activation_case"]
    elif change == "v1_id":
        d["profile_id"] = old["profile_id"]
    elif change == "unknown_id":
        d["profile_id"] = "v3"
    elif change == "v1_settings":
        d["settings"] = old["settings"]
    else:
        d["runtime_commit"] = "0" * 40
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_runtime_baseline(path)


def test_reject_cross_plan_and_tampering(baseline_sources):
    new = selected(baseline_sources, CONV_PROFILE)
    old = selected(baseline_sources)
    profile = load_runtime_baseline(CONV_PROFILE)
    assert new.analysis_plan == CONV_PLAN
    assert CONV_SCOPE in new.evidence[-1].explanation
    for scenario, path in ((new, None), (new, DEFAULT_PROFILE), (old, CONV_PROFILE)):
        with pytest.raises(ValueError):
            selected_build(baseline_sources, scenario, path)
    for key in ("runtime_profile_sha256", "case_manifest_sha256", "index_case", "activation_case"):
        bad = new.model_copy(deep=True)
        bad.formats_and_conditions[key].value = load_runtime_baseline().sha256
        with pytest.raises(ValueError):
            kimi3._check_scenario(bad, baseline_sources[0], runtime_profile=profile)
    with pytest.raises(ValueError):
        replace(profile, settings=profile.settings + profile.settings[:1]).validate()
    with pytest.raises(ValueError, match="C4"):
        audit_kimi3_baseline(None, profile_path=CONV_PROFILE)


def test_source_tamper(tmp_path, monkeypatch):
    altered = tmp_path / "cases.json"
    altered.write_bytes(conv_conditions.CASES.read_bytes() + b" ")
    monkeypatch.setattr(conv_conditions, "CASES", altered)
    with pytest.raises(ValueError):
        conv_conditions.case_definitions()
    with pytest.raises(ValueError):
        conv_conditions.verify_case_sources(tmp_path, altered)


def test_missing_supplement(tmp_path):
    with pytest.raises(FileNotFoundError):
        conv_conditions.verify_case_sources(tmp_path, DEFAULT_MANIFEST)


def test_v2_requires_producer_proof(baseline_sources, monkeypatch):
    checks = []
    monkeypatch.setattr(
        kimi3, "verify_case_sources", lambda root, path: checks.append((root, path))
    )
    with pytest.raises(ValueError, match="outside fixed F02"):
        selected_build(baseline_sources, path=CONV_PROFILE)
    assert checks == [(baseline_sources[0], baseline_sources[1])]
