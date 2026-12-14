import csv
import io
import json

import pytest
from test_kda_producers import inventory as _inventory_fixture

from model2hardware import kda_producer_sources as producers
from model2hardware import reduction_sources as sources
from model2hardware.reduction_analysis import (
    audit_reduction,
    early_reduce_case,
    noop_case,
    quantization_case,
)
from scripts.audit_kimi3_reduction import audit_csv

inventory = _inventory_fixture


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


def test_noop_is_not_zero_copy():
    assert noop_case(destination=False)["action"] == "return_source"
    assert noop_case(destination=True)["action"] is None
    assert noop_case(destination=True, same_object=True)["action"] == "return_destination"
    assert noop_case(destination=True, same_object=False)["action"] == "shape_check_and_copy"
    with pytest.raises(ValueError):
        noop_case(destination=False, same_object=False)
    with pytest.raises(ValueError):
        noop_case(destination=1)


@pytest.mark.parametrize("mode,emulation", [("int8", True), ("mxfp4", False), ("mxfp8", True)])
def test_quantization_rejections(mode, emulation):
    assert (
        quantization_case(mode, defer=False, xpu=False, emulation=emulation)["action"]
        == "raises_not_implemented"
    )
    assert (
        quantization_case(mode, defer=True, xpu=False, emulation=emulation)["action"]
        == "input_alias_no_scale"
    )


def test_quantization_unknown_and_alias():
    assert quantization_case(None, defer=False)["action"] is None
    assert quantization_case("unquantized", defer=False)["action"] == "input_and_scale_alias"
    assert quantization_case("mxfp4", defer=False, xpu=None)["action"] is None
    assert (
        quantization_case("mxfp4", defer=False, xpu=True)["action"]
        == "delegate_quantization_helper"
    )
    with pytest.raises(ValueError):
        quantization_case("unknown", defer=False)
    with pytest.raises(ValueError):
        quantization_case(None, defer=1)


@pytest.mark.parametrize(
    "override",
    [
        {"transform": False},
        {"commutative": True},
        {"sequence_parallel": True},
        {"already_reduced": True},
        {"tp_size": 1},
    ],
)
def test_reduce_guards(override):
    args = dict(
        transform=True,
        commutative=False,
        sequence_parallel=False,
        tp_size=2,
        ep_size=1,
        already_reduced=False,
    )
    assert early_reduce_case(**args)
    args.update(override)
    assert not early_reduce_case(**args)


def test_actual_roundtrip():
    report = audit_reduction()
    assert len(report["layer_indices"]) == 92
    assert report["default_moe_output_dtype"] is None
    assert report == audit_reduction()
    assert {
        r["field"]: json.loads(r["value_json"])
        for r in csv.DictReader(io.StringIO(audit_csv(report)))
    } == report
