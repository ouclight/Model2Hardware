"""C14 policy order and storage contracts are not backend selection."""

import csv
import io
import json
from pathlib import Path

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import dispatch_sources as sources
from model2hardware import kda_producer_sources as producers
from model2hardware.dispatch_analysis import audit_dispatch, norm_contract, norm_priority
from scripts.audit_kimi3_dispatch import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize(
    "inductor,enabled,expected",
    [
        (True, True, ["native"]),
        (True, False, ["vllm_c", "native"]),
        (False, True, ["vllm_c", "native"]),
        (False, False, ["vllm_c", "native"]),
    ],
)
@pytest.mark.parametrize("oink", [False, True])
def test_order(inductor, enabled, expected, oink):
    defaults = (["oink"] if oink else []) + expected
    assert norm_priority(inductor=inductor, compile_enabled=enabled, oink=oink) == defaults
    user = ("custom", "native")
    result = norm_priority(inductor=inductor, compile_enabled=enabled, oink=oink, user=user)
    assert result == [*user, *(p for p in defaults if p not in user)]
    assert (
        norm_priority(inductor=inductor, compile_enabled=enabled, oink=oink, user=tuple(result))
        == result
    )


@pytest.mark.parametrize("dtype", [None, "BF16", "F16", "F32"])
@pytest.mark.parametrize("provider", ["native", "vllm_c", "oink"])
def test_storage_contract(provider, dtype):
    row = norm_contract(provider, dtype)
    assert row["output_dtype_under_successful_call"] == (None if provider == "oink" else dtype)
    assert not row["selected"] and not row["execution_verified"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        norm_priority(inductor=None, compile_enabled=True, oink=False)
    with pytest.raises(ValueError):
        norm_priority(inductor=True, compile_enabled=True, oink=False, user=("",))
    with pytest.raises(ValueError):
        norm_contract("auto", "BF16")
    with pytest.raises(ValueError):
        norm_contract("native", "MXFP4")


def test_real_audit_deterministic_roundtrip():
    report = audit_dispatch()
    assert report == audit_dispatch()
    assert len(report["sources"]["files"]) == 12
    assert len(report["norm_cases"]) == 8
    assert len(report["expert_gates"]) == 13
    assert report["backend_selected"] is None
    rows = csv.DictReader(io.StringIO(audit_csv(report)))
    assert {r["field"]: json.loads(r["value_json"]) for r in rows} == report
    assert not report["product_metrics_modified"]


def test_source_restore_and_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "dispatch.json"
    sources.run(root, receipt, fetch=True)
    before = receipt.read_bytes()
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.run(root, receipt)
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: io.BytesIO(data[1]))
    sources.run(root, receipt, fetch=True)
    assert before == receipt.read_bytes()
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        sources.run(root, receipt, fetch=True)
    assert target.read_bytes() == b"tampered"


def test_license_and_source_verification():
    receipt = sources.run(Path("sources"))
    assert receipt["files"][0]["path"] == "LICENSE"
    root = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT
    for row in receipt["files"][1:]:
        assert b"SPDX-License-Identifier: Apache-2.0" in (root / row["path"]).read_bytes()[:300]
