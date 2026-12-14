"""Router resolution is not expert admission."""

import csv
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import router_sources as sources
from model2hardware.router_analysis import (
    audit_router,
    biased_sigmoid_method,
    decomposed_requirement,
)
from scripts.audit_kimi3_router import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize(
    "groups,expected", [(None, "MiniMax2"), (0, "MiniMax2"), (1, "DeepSeekV3"), (2, "DeepSeekV3")]
)
def test_group_method(groups, expected):
    assert biased_sigmoid_method(groups, True) == expected
    assert biased_sigmoid_method(groups, False) == "Unspecified"


@pytest.mark.parametrize("value", [None, True, False])
def test_substitution(value):
    assert decomposed_requirement(value) is value


@pytest.mark.parametrize("value", [-1, True, "1"])
def test_invalid_groups(value):
    with pytest.raises(ValueError):
        biased_sigmoid_method(value, True)


def test_real_resolution_and_roundtrip():
    report = audit_router()
    r = report["resolution"]
    assert r["router_class"] == "GroupedTopKRouter"
    assert r["grouped_method"] == "DeepSeekV3"
    assert r["fallback_method"] == "MiniMax2"
    assert r["routing_method_preserved"] is False
    assert r["supports_monolithic_kernels"] is True
    assert r["require_decomposed_backend"] is None
    assert all(
        c["admissible"] is None and not c["selected"]
        for c in report["candidate_cases_no_substitution"]
    )
    assert report["default_moe_output_dtype"] is None
    assert report == audit_router()
    assert {
        row["field"]: json.loads(row["value_json"])
        for row in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report


def test_restore_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "router.json"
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
