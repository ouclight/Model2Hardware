"""C15 exclusions are not deployment admission or selection."""

import csv
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import trtllm_sources as sources
from model2hardware.trtllm_analysis import CLASSES, audit_trtllm, class_case, output_contract
from scripts.audit_kimi3_trtllm import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("batch", [None, False, True])
def test_batch(name, batch):
    row = class_case(name, batch_invariant=batch)
    assert row["admissible"] is (False if batch else None)
    assert not row["selected"]


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("key", [None, "unquantized", "mxfp8"])
def test_quant(name, key):
    row = class_case(name, activation_key=key)
    assert row["excluded_by_reviewed_checks"] == (
        key is not None and key not in row["supported_activation_keys"]
    )


@pytest.mark.parametrize("name", CLASSES)
def test_routing(name):
    for kw in ({"has_hash_routing": True}, {"require_decomposed": True}):
        assert class_case(name, **kw)["excluded_by_reviewed_checks"] == (name == CLASSES[0])


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("defer", [False, True])
def test_output(name, defer):
    row = output_contract(name, deferred=defer)
    expected = "BF16" if name == CLASSES[0] and not defer else None
    assert row["finalized_output_dtype_under_successful_call"] == expected
    assert row["internal_accumulation_dtype"] is None and not row["selected"]
    if name != CLASSES[0]:
        typed = output_contract(name, deferred=defer, destination_dtype="F16")
        assert typed["finalized_output_dtype_under_successful_call"] == (None if defer else "F16")


def test_invalid():
    for kw in ({"batch_invariant": 1}, {"activation_key": "FP8"}):
        with pytest.raises(ValueError):
            class_case(CLASSES[0], **kw)
    with pytest.raises(ValueError):
        class_case("auto")
    with pytest.raises(ValueError):
        output_contract(CLASSES[0], deferred=None)


def test_real_roundtrip():
    report = audit_trtllm()
    assert report == audit_trtllm()
    assert len(report["sources"]["files"]) == 2
    assert all(r["admissible"] is False for r in report["batch_invariant_cases"])
    assert all(r["admissible"] is None for r in report["classes"])
    rows = csv.DictReader(io.StringIO(audit_csv(report)))
    assert {r["field"]: json.loads(r["value_json"]) for r in rows} == report
    assert report["backend_selected"] is None and not report["product_metrics_modified"]


def test_restore_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "trtllm.json"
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
    assert target.read_bytes() == b"tampered"
