import csv
import io
import json

import pytest

from model2hardware.precision_chain import audit_precision_chain, chain_case
from scripts.audit_kimi3_precision_chain import audit_csv


def case(**changes):
    return chain_case(
        **{
            "input_dtype": "BF16",
            "shared_dtype": "BF16",
            "linear": "batch_invariant_bf16",
            "expert": "HummingIndexedExperts",
            "norm": "native",
            **changes,
        }
    )


@pytest.mark.parametrize("norm", ["native", "vllm_c"])
def test_conditional_chain_is_not_admission(norm):
    row = case(norm=norm)
    assert row["merged_output_dtype_under_premises"] == "BF16"
    assert row["admissible"] is None
    assert row["default_moe_output_dtype"] is None
    assert not row["selected"]
    assert row["admission_blockers"]
    assert all(s["accumulation_dtype"] is None for s in row["stages"])


@pytest.mark.parametrize("expert", ["MarlinExperts", "BatchedHummingGroupedExperts"])
def test_incompatible_branches_cannot_prove_type(expert):
    row = case(expert=expert)
    assert row["status"] == "rejected"
    assert row["merged_output_dtype_under_premises"] is None
    assert all(s["storage_dtype_under_premises"] is None for s in row["stages"])


@pytest.mark.parametrize(
    "changes",
    [
        {"input_dtype": None},
        {"shared_dtype": None},
        {"deferred": True},
        {"norm": "oink"},
        {"norm": "unselected"},
        {"linear": "auto_cuda"},
        {"linear": "unselected"},
    ],
)
def test_missing_premise_stays_unknown(changes):
    assert case(**changes)["merged_output_dtype_under_premises"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"input_dtype": "FP32"},
        {"expert": "invented"},
        {"deferred": 1},
        {"norm": "invented"},
        {"linear": "invented"},
    ],
)
def test_invalid_cases(changes):
    with pytest.raises(ValueError):
        case(**changes)


def test_pinned_report_roundtrip():
    report = audit_precision_chain()
    assert report == audit_precision_chain()
    assert report["baseline_moe_outputs_unknown"] == 92
    assert len(report["cases"]) == 18
    assert sum(r["status"] == "rejected" for r in report["cases"]) == 9
    assert sum(r["status"] == "conditional_type_chain" for r in report["cases"]) == 2
    assert report["approved_profile"]["settings"]["moe_backend"] is None
    assert "VLLM_BATCH_INVARIANT" in report["unexpressed_conditions"]
    assert not report["f01_complete"]
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report


def test_missing_sources_rejected(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        audit_precision_chain(tmp_path)
