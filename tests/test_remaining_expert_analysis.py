import csv
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import remaining_expert_sources as sources
from model2hardware.remaining_expert_analysis import (
    audit_remaining_experts,
    candidate_case,
    output_contract,
)
from scripts.audit_kimi3_remaining_experts import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize("family", ["marlin", "humming"])
@pytest.mark.parametrize("two_sided", [None, False, True])
def test_no_implicit_admission(family, two_sided):
    result = candidate_case(family, fi_nvl_two_sided=two_sided)
    assert result["admissible"] is (False if family == "marlin" and two_sided else None)
    assert not result["selected"]


@pytest.mark.parametrize("dtype", [None, "BF16", "FP16", "FP32"])
def test_output_destination_not_deferred_proof(dtype):
    assert output_contract(dtype, deferred=False)["returned_tensor_dtype"] == dtype
    assert output_contract(dtype, deferred=True)["returned_tensor_dtype"] is None


def test_invalid_premises():
    with pytest.raises(ValueError):
        candidate_case("other")
    with pytest.raises(ValueError):
        candidate_case("marlin", fi_nvl_two_sided=1)
    with pytest.raises(ValueError):
        output_contract("FP8", deferred=False)
    with pytest.raises(ValueError):
        output_contract("BF16", deferred=1)


def test_actual_roundtrip():
    report = audit_remaining_experts()
    assert len(report["layer_indices"]) == 92
    assert report["default_moe_output_dtype"] is None
    assert report["contracts"]["HummingExpertsBase"]["batch_invariance"] is True
    assert report["contracts"]["MarlinExpertsBase"]["batch_invariance"] is None
    assert report == audit_remaining_experts()
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report


def test_restore_and_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "remaining.json"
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
