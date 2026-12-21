import csv
import io
import json
from itertools import product

import pytest

from model2hardware.norm_path_analysis import audit_norm_path, norm_envelope
from scripts.audit_kimi3_norm_path import audit_csv


def case(**overrides):
    args = dict(
        input_dtype="BF16",
        priority=("vllm_c", "native"),
        c_supported=True,
        c_args=None,
        oink_supported=None,
        oink_args=None,
        eager_no_overrides=True,
    )
    args.update(overrides)
    return norm_envelope(**args)


def test_unresolved_c_choice_preserves_common_storage():
    row = case()
    assert row["possible_eager_providers_under_premises"] == ["vllm_c", "native"]
    assert row["common_output_storage_dtype_under_premises"] == "BF16"
    assert not row["selected"]
    assert row["compiled_output_storage_dtype"] is None
    assert row["accumulation_dtype"] is None


@pytest.mark.parametrize("eager", [False, None])
def test_no_fake_to_compiled_inference(eager):
    assert case(eager_no_overrides=eager)["common_output_storage_dtype_under_premises"] is None


@pytest.mark.parametrize("gate", [False, None, True])
def test_oink_uncertainty_not_false(gate):
    row = case(priority=("oink", "vllm_c"), oink_supported=gate, oink_args=True)
    assert (row["common_output_storage_dtype_under_premises"] == "BF16") == (gate is False)
    if gate is True:
        assert row["possible_eager_providers_under_premises"] == ["oink"]


def test_native_truncates_and_empty_falls_back():
    for priority in ((), ("native", "oink")):
        assert case(priority=priority)["possible_eager_providers_under_premises"] == ["native"]
    assert case(c_args=False)["possible_eager_providers_under_premises"] == ["native"]
    assert case(input_dtype=None)["common_output_storage_dtype_under_premises"] is None


@pytest.mark.parametrize(
    "kwargs", [{"c_args": 1}, {"priority": ("plugin",)}, {"input_dtype": "F32"}]
)
def test_invalid_premises(kwargs):
    with pytest.raises(ValueError):
        case(**kwargs)


def test_report_roundtrip_and_determinism():
    report = audit_norm_path()
    assert report == audit_norm_path()
    assert len(report["cases"]) == 6
    assert not report["f01_complete"]
    assert report["default_moe_output_dtype"] is None
    assert {
        row["field"]: json.loads(row["value_json"])
        for row in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report


def test_missing_sources_fail_closed(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        audit_norm_path(tmp_path)


def test_envelope_matches_all_boolean_completions():
    names = ("c_supported", "c_args", "oink_supported", "oink_args")
    for flags in product((True, False, None), repeat=4):
        reachable = set()
        for concrete in product(*[(False, True) if v is None else (v,) for v in flags]):
            cs, ca, os, oa = concrete
            reachable.add("oink" if os and oa else "vllm_c" if cs and ca else "native")
        row = case(priority=("oink", "vllm_c", "native"), **dict(zip(names, flags, strict=True)))
        assert set(row["possible_eager_providers_under_premises"]) == reachable
