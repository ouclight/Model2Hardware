"""C13: do not promote conditional examples into selected deployment facts."""

import copy
import csv
import io
import json
from pathlib import Path

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import tail_analysis as analysis
from model2hardware import tail_sources as sources
from scripts.audit_kimi3_tail import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize("dtype", [None, "BF16"])
@pytest.mark.parametrize("linear", ["unselected", "batch_invariant_bf16"])
@pytest.mark.parametrize("norm", ["unselected", "native"])
@pytest.mark.parametrize("expert", ["modular_finalized", "monolithic", "deferred"])
def test_contract_chain(dtype, linear, norm, expert):
    case = analysis.tail_case(dtype, linear=linear, norm=norm, expert=expert, shared_dtype="BF16")
    known = (
        dtype == "BF16"
        and linear != "unselected"
        and norm == "native"
        and expert == "modular_finalized"
    )
    assert case["merged_output_dtype"] == ("BF16" if known else None)
    assert not case["selected"] and case["gemm_accumulation_dtype"] is None
    assert (
        analysis.tail_case(dtype, linear=linear, norm=norm, expert=expert)["merged_output_dtype"]
        is None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dtype": "MXFP4"},
        {"input_dtype": "BF16", "linear": "auto"},
        {"input_dtype": "BF16", "norm": "cuda"},
        {"input_dtype": "BF16", "expert": "auto"},
        {"input_dtype": "BF16", "shared_dtype": "F32"},
    ],
)
def test_unreviewed_cases_rejected(kwargs):
    with pytest.raises(ValueError):
        analysis.tail_case(**kwargs)


def test_orchestration_readonly_roundtrip(monkeypatch):
    base = {
        "layers": [{"node_id": "moe", "final_moe_output_dtype": None}],
        "evidence": {},
        "conditions": [],
        "summary": {"unresolved_moe_outputs": 1, "attnres_conditional_dtype_calls": 95},
    }
    before = copy.deepcopy(base)
    monkeypatch.setattr(analysis, "audit_experts", lambda *a, **kw: base)
    monkeypatch.setattr(analysis, "run", lambda *a: {"files": []})
    monkeypatch.setattr(analysis, "verify_linear_sources", lambda *a: {"files": []})
    monkeypatch.setattr(analysis, "PROOFS", ())
    report = analysis.audit_tail(None)
    assert base == before and report["layers"][0]["final_moe_output_dtype"] is None
    assert report["summary"]["conditional_tail_examples"] == 1
    rows = list(csv.DictReader(io.StringIO(audit_csv(report))))
    restored = json.loads(rows[0]["details_json"])
    restored["layers"] = [json.loads(r["details_json"]) for r in rows[1:]]
    assert restored == report == analysis.audit_tail(None)


def test_source_restoration_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "tail.json"
    sources.run(root, receipt, fetch=True)
    original = receipt.read_bytes()
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == original
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)
    assert target.read_bytes() == b"tampered"


def test_verified_ranges():
    receipt = sources.run(Path("sources"))
    assert len(receipt["files"]) == 3
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for _, name, first, last, _ in analysis.PROOFS:
        assert 1 <= first <= last <= len((root / name).read_bytes().splitlines())
