import csv
import io
import json
import shutil
from pathlib import Path

import pytest

from model2hardware import torch_linear_sources as torch_sources
from model2hardware.linear_path_analysis import audit_linear_path, native_linear_case, plan_shapes
from model2hardware.precision_chain import chain_case
from scripts.audit_kimi3_linear_path import audit_csv


def test_literal_keys_without_execution():
    assert plan_shapes("SM121_SKINNY_GEMM_PLANS: dict = {(2, 3): danger()}") == [(2, 3)]
    for text in ("pass", "SM121_SKINNY_GEMM_PLANS: dict = {(-1, 3): 0}"):
        with pytest.raises(ValueError):
            plan_shapes(text)


@pytest.mark.parametrize(
    "weight, native", [(True, True), (False, True), (None, True), (True, None), (True, False)]
)
def test_native_contract_premises(weight, native):
    row = native_linear_case("BF16", matching_weight=weight, native_2d_no_bias_no_overrides=native)
    assert row["output_storage_dtype"] == ("BF16" if weight is True and native is True else None)
    assert row["accumulation_dtype"] is None
    assert not row["selected"]


def test_native_chain_not_batch_invariant_or_admission():
    row = chain_case(
        input_dtype="BF16",
        shared_dtype="BF16",
        expert="MarlinExperts",
        norm="native",
        linear="torch214_native_2d_bf16",
    )
    assert row["merged_output_dtype_under_premises"] == "BF16"
    assert row["admissible"] is None
    assert not row["compatibility"]["batch_invariant_premise"]


def test_torch_tampering_and_missing_sources(tmp_path):
    with pytest.raises(FileNotFoundError):
        torch_sources.run(tmp_path)
    for name in torch_sources.FILES:
        rel = Path("runtimes/pytorch") / torch_sources.COMMIT / name
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("sources") / rel, dest)
    assert torch_sources.run(tmp_path)["version"] == "2.14.0"
    dest.write_text("tamper")
    with pytest.raises(ValueError):
        torch_sources.run(tmp_path, fetch=True)


def test_real_shapes_and_roundtrip():
    report = audit_linear_path()
    assert [r["weight_shape"] for r in report["projections"]] == [[3584, 7168], [7168, 3584]]
    assert all(r["ordinary_cuda_branch"] == "F.linear" for r in report["projections"])
    assert not report["f01_complete"]
    assert report == audit_linear_path()
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report
