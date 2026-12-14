import csv
import hashlib
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import native_boundary_sources as sources
from model2hardware.native_boundary_analysis import (
    audit_native_boundary,
    mxfp8_contract,
    sum_contract,
)
from scripts.audit_kimi3_native_boundary import audit_csv

inventory = _inventory_fixture


def test_repository_license_exception_is_bounded():
    raw = b"// synthetic test, no SPDX"
    blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    row = {"size": len(raw), "sha": hashlib.sha1(blob).hexdigest()}
    name = "csrc/moe/moe_align_sum_kernels.cu"
    assert sources.check_blob(raw, row, name) == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        sources.check_blob(raw + b"tamper", row, name)
    with pytest.raises(ValueError):
        sources.check_blob(raw, row, "csrc/unreviewed.cu")


def test_restore_and_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "reduction.json"
    sources.run(root, receipt, fetch=True)
    before = receipt.read_bytes()
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == before
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)


@pytest.mark.parametrize("dtype", ["BF16", "FP16", "F32"])
def test_sum_storage_is_not_accumulator(dtype):
    assert sum_contract(dtype, matching_output=True)["accumulation_dtype"] == "F32"
    assert sum_contract(dtype, matching_output=True)["written_scalar_dtype"] == dtype
    for match in (False, None):
        assert sum_contract(dtype, matching_output=match)["written_scalar_dtype"] is None


@pytest.mark.parametrize("provider", ["torch", "triton"])
def test_local_scale_shape(provider):
    row = mxfp8_contract(provider, width=96, rows=3)
    assert row["value_shape"] == [3, 96]
    assert row["scale_shape"] == [3, 3]
    assert row["scale_dtype"] == "uint8_UE8M0"
    assert not row["selected"]


@pytest.mark.parametrize("provider", ["flashinfer", "xpu", "unselected"])
def test_external_outputs_unknown(provider):
    assert mxfp8_contract(provider, width=64, rows=1)["value_dtype"] is None


def test_invalid_premises():
    for width in (0, 31, True):
        with pytest.raises(ValueError):
            mxfp8_contract("torch", width=width, rows=1)
    with pytest.raises(ValueError):
        sum_contract("INT8", matching_output=True)
    with pytest.raises(ValueError):
        sum_contract("BF16", matching_output=1)
    assert sum_contract(None, matching_output=True)["accumulation_dtype"] is None


def test_actual_roundtrip():
    report = audit_native_boundary()
    assert len(report["layer_indices"]) == 92
    assert report["default_moe_output_dtype"] is None
    assert report == audit_native_boundary()
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report
