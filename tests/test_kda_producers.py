"""C7 evidence integrity and conditional producer accounting; no upstream execution."""

import copy
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from model2hardware import kda_producer_sources as sources
from model2hardware.cli import json_text
from model2hardware.kda_convolution import convolution_boundary
from scripts import audit_kimi3_producers as audit_tool


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    root = tmp_path / "sources"
    runtime = root / "runtimes/vllm" / sources.RUNTIME_COMMIT
    names = ("LICENSE", "vllm/example.py")
    data = (b"synthetic license\n", b"# SPDX-License-Identifier: Apache-2.0\n# fixture\n")
    records = []
    for name, raw in zip(names, data, strict=True):
        path = runtime / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        records.append(
            {
                "path": name,
                "mode": "100644",
                "type": "blob",
                "size": len(raw),
                "sha": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
            }
        )
    tree = json_text({"sha": sources.RUNTIME_COMMIT, "truncated": False, "tree": records})
    (runtime / "metadata").mkdir()
    (runtime / "metadata/git-tree.json").write_text(tree)
    monkeypatch.setattr(sources, "TREE_SHA256", hashlib.sha256(tree.encode()).hexdigest())
    monkeypatch.setattr(sources, "FILES", names)
    receipt = tmp_path / "receipt.json"
    sources.collect(root, receipt)
    return root, runtime, receipt, data


def test_repeat_and_missing_file_restore_pinned_bytes(inventory, monkeypatch):
    root, runtime, receipt, data = inventory
    before = receipt.read_bytes()
    sources.collect(root, receipt)
    assert receipt.read_bytes() == before
    target = runtime / "vllm/example.py"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        sources.verify(root, receipt)
    response = io.BytesIO(data[1])
    response.headers = {"Content-Length": str(len(data[1]))}
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: response)
    sources.collect(root, receipt)
    assert target.read_bytes() == data[1]
    assert receipt.read_bytes() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("path", "../../escape"),
        ("bytes", True),
        ("bytes", 999),
        ("git_blob_sha1", "0" * 40),
        ("url", "https://example.invalid/"),
        ("sha256", "G" * 64),
        ("sha256", "0" * 64),
    ],
)
def test_receipt_tamper_rejected(inventory, field, value):
    root, _, receipt, _ = inventory
    report = json.loads(receipt.read_bytes())
    report["files"][0][field] = value
    receipt.write_text(json_text(report))
    with pytest.raises(ValueError):
        sources.verify(root, receipt)


@pytest.mark.parametrize("change", ["source", "tree", "symlink", "duplicate", "large"])
def test_tamper_no_overwrite(inventory, change):
    root, runtime, receipt, _ = inventory
    target = runtime / "vllm/example.py"
    if change == "source":
        target.write_bytes(b"do not overwrite")
    elif change == "tree":
        (runtime / "metadata/git-tree.json").write_text("{}")
    elif change == "symlink":
        target.unlink()
        target.symlink_to(runtime / "LICENSE")
    elif change == "duplicate":
        receipt.write_text('{"files":[],"files":[]}')
    else:
        receipt.write_bytes(b" " * (128 * 1024 + 1))
    before = receipt.read_bytes()
    with pytest.raises(ValueError):
        sources.collect(root, receipt)
    assert receipt.read_bytes() == before
    if change == "source":
        assert target.read_bytes() == b"do not overwrite"


@pytest.mark.parametrize("heads,dim", [(2, 4), (1, 1), (96, 128)])
def test_geometry_enumerated_and_dtype_unknown(heads, dim):
    actual = audit_tool.projection_geometry(heads, dim)
    elements = [(part, h, d) for part in range(4) for h in range(heads) for d in range(dim)]
    count = len(elements) + len(list(range(dim))) + len(list(range(heads)))
    padded = count
    while padded % 16:
        padded += 1
    assert actual["packed_elements"] == padded
    assert actual["padding_elements"] == padded - count
    assert actual["storage_dtype"] is actual["payload_bytes"] is None
    if heads == 96:
        assert padded == 49376 and count == padded


@pytest.mark.parametrize("args", [(True, 4), (2, 0), (2.0, 4), (-1, 4)])
def test_bad_geometry(args):
    with pytest.raises(ValueError):
        audit_tool.projection_geometry(*args)


def test_conditional_audit_csv_determinism_and_no_mutation(inventory, monkeypatch):
    root, runtime, receipt, _ = inventory
    boundary = convolution_boundary(2, 4, 4, weight_verified=True)
    boundary["node_id"] = "synthetic.convolution"
    base = {
        "convolution_boundaries": [boundary],
        "profile": {},
        "profile_sha256": "0" * 64,
        "input_snapshot": {},
        "input_scenario_unchanged": {},
        "evidence": {},
        "access_unit": "B per single-request Decode token",
        "open_technical_questions": {"pool_and_lifetimes": "unknown"},
    }
    before = copy.deepcopy(base)
    monkeypatch.setattr(audit_tool, "audit_kimi3_convolution", lambda *a, **kw: copy.deepcopy(base))
    monkeypatch.setattr(audit_tool, "FACTS", (("synthetic", "vllm/example.py", 1, 2, "test only"),))
    config = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "ignore": ["re:.*self_attn.*"],
        }
    }
    path = root / "models/moonshotai/Kimi-K3" / audit_tool.MODEL_COMMIT / "config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json_text({"text_config": config}))
    row = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
    monkeypatch.setattr(audit_tool, "_manifest_records", lambda p: ({}, {"model/config.json": row}))
    report = audit_tool.audit(None, sources_root=root, receipt_path=receipt)
    assert base == before
    assert report["summary"]["convolution_read"]["value"] == 48 + 144 + 384 + 4
    assert report["summary"]["convolution_write"]["value"] is None
    assert report["summary"]["index_read_bytes"] == 4
    assert not report["product_metrics_modified"] and not report["complete_runtime_analysis"]
    assert report["convolution_boundaries"][0]["projection"]["storage_dtype"] is None
    assert audit_tool.audit(None, sources_root=root, receipt_path=receipt) == report
    rows = list(csv.DictReader(io.StringIO(audit_tool.audit_csv(report))))
    restored = json.loads(rows[0]["details_json"])
    restored["convolution_boundaries"] = [json.loads(r["details_json"]) for r in rows[1:]]
    assert restored == report


def test_real_receipt_inventory_and_license_allowlist():
    # This check needs tracked files only; large M0 metadata is restored separately.
    receipt = json.loads(sources.RECEIPT.read_bytes())
    assert [r["path"] for r in receipt["files"]] == list(sources.FILES)
    assert len(sources.FILES) == 19
    for row in receipt["files"]:
        path = Path("sources/runtimes/vllm") / sources.RUNTIME_COMMIT / row["path"]
        data = path.read_bytes()
        assert (
            sources.check_blob(
                data, {"size": row["bytes"], "sha": row["git_blob_sha1"]}, row["path"]
            )
            == row["sha256"]
        )
