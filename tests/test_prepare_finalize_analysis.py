import csv
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import prepare_finalize_sources as sources
from model2hardware.prepare_finalize_analysis import (
    FORMATS,
    audit_prepare_finalize,
    class_methods,
    format_compatible,
    local_branch,
    pairing,
)
from scripts.audit_kimi3_prepare_finalize import audit_csv

inventory = _inventory_fixture


@pytest.mark.parametrize("expert", FORMATS)
@pytest.mark.parametrize("prepare", FORMATS)
def test_directional_formats(expert, prepare):
    allowed = {
        ("Standard", "Standard"),
        ("PaddedStandard", "Standard"),
        ("PaddedStandard", "PaddedStandard"),
        ("BatchedExperts", "BatchedExperts"),
    }
    assert format_compatible(expert, prepare) == ((expert, prepare) in allowed)


def branch(**overrides):
    args = dict(
        passthrough=False,
        all2all=False,
        allow_new=True,
        xpu_batched=False,
        dp_size=1,
        monolithic=False,
    )
    args.update(overrides)
    return local_branch(**args)


@pytest.mark.parametrize(
    "field", ["passthrough", "all2all", "allow_new", "xpu_batched", "dp_size", "monolithic"]
)
def test_unknown_not_selected(field):
    row = branch(**{field: None})
    assert row["branch"] is None
    assert row["admissible"] is None
    assert not row["selected"]


def test_branch_order():
    assert branch()["branch"] == "NoDPEPModular"
    assert branch(monolithic=True)["branch"] == "NoDPEPMonolithic"
    assert branch(passthrough=True)["branch"] == "passthrough_outside_scope"
    assert branch(allow_new=False)["branch"] == "no_new_interface"
    assert branch(xpu_batched=True)["branch"] == "xpu_batched_outside_scope"
    assert branch(dp_size=2)["branch"] == "naive_dp_ep_outside_scope"
    assert branch(all2all=True)["branch"] is None


@pytest.mark.parametrize("name", ["MarlinExperts", "BatchedMarlinExperts"])
def test_marlin_batch_excluded(name):
    row = pairing(name, "Standard", batch_invariant=True)
    assert "batch_invariance_not_supported" in row["reasons"]
    assert row["admissible"] is False


def test_humming_format_not_admission():
    assert pairing("HummingGroupedExperts", "Standard", batch_invariant=True)["admissible"] is None
    assert (
        pairing("BatchedHummingGroupedExperts", "Standard", batch_invariant=False)["admissible"]
        is False
    )


def test_invalid_inputs():
    for kwargs in ({"dp_size": 0}, {"dp_size": True}, {"all2all": 1}):
        with pytest.raises(ValueError):
            branch(**kwargs)
    with pytest.raises(ValueError):
        format_compatible("unknown", "Standard")
    with pytest.raises(ValueError):
        pairing("unknown", "Standard", batch_invariant=False)
    with pytest.raises(ValueError):
        pairing("MarlinExperts", "Standard", batch_invariant=1)
    with pytest.raises(ValueError):
        class_methods("x = 1", "Missing")


def test_actual_roundtrip():
    report = audit_prepare_finalize()
    assert len(report["layer_indices"]) == 92
    assert report["default_moe_output_dtype"] is None
    assert (
        "_supports_batch_invariance" not in report["marlin_inheritance"]["mixin_declared_methods"]
    )
    assert report == audit_prepare_finalize()
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report


def test_restore_and_tamper(inventory, tmp_path, monkeypatch):
    root, runtime, _, data = inventory
    monkeypatch.setattr(sources, "FILES", producers.FILES)
    monkeypatch.setattr(sources, "TREE_SHA256", producers.TREE_SHA256)
    receipt = tmp_path / "prepare.json"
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
