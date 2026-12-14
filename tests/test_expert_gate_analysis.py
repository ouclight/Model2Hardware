import csv
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import expert_gate_sources as sources
from model2hardware import kda_producer_sources as producers
from model2hardware.expert_gate_analysis import (
    audit_expert_gate,
    deepgemm_case,
    substitution_absence,
)
from scripts.audit_kimi3_expert_gate import audit_csv

inventory = _inventory_fixture


def test_absence():
    assert substitution_absence({}, {})["require_decomposed_backend"] is False
    assert substitution_absence({"approximate_experts": None}, {})["declarations_absent"]


@pytest.mark.parametrize("value", [{}, [], False, {"0": [1]}])
def test_present_is_not_absent(value):
    row = substitution_absence({}, {"approximate_experts": value})
    assert not row["declarations_absent"]
    assert row["substitution_present"] is None
    assert row["require_decomposed_backend"] is None


def test_nested_and_conflict():
    root = {"compression_config": {"transform_config": {"expert_substitution": {}}}}
    assert not substitution_absence(root, {})["declarations_absent"]
    assert substitution_absence(root, {"approximate_experts": []})["conflicting_declarations"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_invariant": True},
        {"activation_key": "mxfp8"},
        {"activation_key": "unquantized"},
        {"fi_nvl_two_sided": True},
        {"fi_nvl_one_sided": True},
    ],
)
def test_deepgemm_exclusions(kwargs):
    assert deepgemm_case(**kwargs)["admissible"] is False


def test_unknown_not_admitted():
    for row in (deepgemm_case(), deepgemm_case(activation_key="fp8_dynamic_128_sym")):
        assert row["admissible"] is None
        assert not row["selected"]
    with pytest.raises(ValueError):
        deepgemm_case(batch_invariant=1)
    with pytest.raises(ValueError):
        deepgemm_case(activation_key="FP8")


def test_actual_roundtrip():
    report = audit_expert_gate()
    assert report["substitution"]["declarations_absent"]
    assert report["substitution"]["substitution_present"] is False
    assert len(report["layer_indices"]) == 92
    assert report["default_moe_output_dtype"] is None
    assert report == audit_expert_gate()
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report


def test_restore_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "gates.json"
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
