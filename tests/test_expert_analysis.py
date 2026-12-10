"""C12 interface premises must never become selected full-model dtype facts."""

import copy
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_kda_producers import inventory as _inventory_fixture
from test_loading_analysis import inputs
from test_mlp_analysis import fixture_boundary

from model2hardware import expert_analysis as analysis
from model2hardware import expert_sources as sources
from model2hardware import kda_producer_sources as producers
from model2hardware.loading_analysis import normalize_case, trace_layers
from scripts.audit_kimi3_experts import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize("kind", ["modular_finalized", "monolithic", "deferred"])
@pytest.mark.parametrize("dtype", [None, "BF16", "F16", "F32"])
def test_interface_output_depends_on_premise(kind, dtype):
    case = analysis.interface_case(kind, dtype)
    expected = dtype if kind == "modular_finalized" else None
    assert case["final_token_output_dtype_under_premise"] == expected
    assert case["status"] == ("conditional_verified" if expected else "unresolved")
    assert not case["selected"] and case["internal_compute_dtype"] is None


@pytest.mark.parametrize("kind,dtype", [("auto", "BF16"), ("modular_finalized", "MXFP4")])
def test_unknown_case_fails_closed(kind, dtype):
    with pytest.raises(ValueError):
        analysis.interface_case(kind, dtype)


def test_orchestration_retains_unknown_and_roundtrips(monkeypatch):
    quant, layers = inputs()
    base = {
        "layers": trace_layers(layers, normalize_case(quant, "KimiK3ForConditionalGeneration")),
        "evidence": {},
        "profile": "synthetic",
        "profile_sha256": "a" * 64,
        "input_snapshot": {},
        "conditions": [],
        "summary": {"attnres_conditional_dtype_calls": 5},
    }
    config, ck, _ = fixture_boundary()
    config["latent_moe_use_norm"] = True
    before = copy.deepcopy(base)
    monkeypatch.setattr(analysis, "audit_loading", lambda *a, **kw: base)
    monkeypatch.setattr(analysis, "run", lambda *a: {"files": []})
    monkeypatch.setattr(analysis, "verify_norm_sources", lambda *a: {"files": []})
    monkeypatch.setattr(analysis, "PROOFS", ())
    monkeypatch.setattr(
        analysis,
        "load_kimi3_sources",
        lambda *a: SimpleNamespace(text_config=config, checkpoint=ck),
    )
    report = analysis.audit_experts(SimpleNamespace())
    assert base == before
    assert report["summary"] == {
        "moe_layers": 2,
        "norm_headers_present": 0,
        "unresolved_moe_outputs": 2,
        "attnres_conditional_dtype_calls": 5,
    }
    assert all(r["final_moe_output_dtype"] is None for r in report["layers"])
    rows = list(csv.DictReader(io.StringIO(audit_csv(report))))
    restored = json.loads(rows[0]["details_json"])
    restored["layers"] = [json.loads(r["details_json"]) for r in rows[1:]]
    assert restored == report == analysis.audit_experts(SimpleNamespace())
    config["latent_moe_use_norm"] = False
    with pytest.raises(ValueError):
        analysis.audit_experts(SimpleNamespace())


def test_source_restoration_and_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "c12-receipt.json"
    sources.run(root, receipt, fetch=True)
    before = receipt.read_bytes()
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert receipt.read_bytes() == before and target.read_bytes() == data[1]
    target.write_bytes(b"modified")
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)
    assert target.read_bytes() == b"modified"


def test_real_source_ranges():
    receipt = sources.run(Path("sources"))
    assert len(receipt["files"]) == 4
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for _, name, first, last, _ in analysis.PROOFS:
        assert 1 <= first <= last <= len((root / name).read_bytes().splitlines())
