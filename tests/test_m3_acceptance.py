import base64
import importlib.util
import json
import re
from pathlib import Path

import pytest

from model2hardware.cli import MAX_INPUT_BYTES, json_text
from model2hardware.contracts import Artifact
from model2hardware.report_bundle import MAX_BLOCK_BYTES, build_bundle, write_bundle

ROOT = Path(__file__).parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = load_module("m3c_audit", "evals/m3/audit_delivery.py")
EXPORT = load_module("m3c_export", "scripts/export_m3.py")


def test_delivery_audit_without_sources_or_browser(payload, tmp_path):
    artifact = Artifact.model_validate(payload)
    files = build_bundle(artifact, input_sha256="a" * 64)
    write_bundle(tmp_path / "report", files)
    result = AUDIT.audit(tmp_path / "report")
    assert result["status"] == "delivery_data_verified"
    assert result["counts"]["node"] == 5
    assert result["metrics"] == 0
    assert result["visual_acceptance"] == "requires_human_review"
    original = artifact.model_dump(mode="json")
    for item in result["review_items"]:
        value = original
        for part in item["json_pointer"].strip("/").split("/"):
            value = value[int(part)] if isinstance(value, list) else value[part]
        assert value == item["original"]


@pytest.mark.parametrize("name", ["analysis.json", "nodes.csv", "report.html"])
def test_delivery_audit_rejects_changed_files(payload, tmp_path, name):
    files = build_bundle(Artifact.model_validate(payload), input_sha256="a" * 64)
    write_bundle(tmp_path / "report", files)
    (tmp_path / "report" / name).write_bytes(files[name] + b" ")
    with pytest.raises(ValueError, match="manifest mismatch"):
        AUDIT.audit(tmp_path / "report")


@pytest.mark.parametrize("fault", ["field", "missing", "navigation"])
def test_delivery_audit_checks_records_not_just_file_hashes(payload, fault):
    artifact = Artifact.model_validate(payload)
    files = build_bundle(artifact, input_sha256="a" * 64)
    _, index, records, _ = AUDIT.decode_html(files["report.html"])
    if fault == "field":
        records["node"]["matmul"]["node"]["label"] = "altered"
    elif fault == "missing":
        del records["tensor"]["x"]
    else:
        records["node"]["linear"]["navigation"]["children"] = []
    with pytest.raises(ValueError):
        AUDIT.verify_records(artifact, index, records)


def test_delivery_audit_bounds_uncompressed_blocks(payload):
    files = build_bundle(Artifact.model_validate(payload), input_sha256="a" * 64)
    html = files["report.html"].decode()
    match = re.search(r'id="bootstrap">([^<]+)</script>', html)
    assert match is not None
    bootstrap = json.loads(base64.b64decode(match[1]))
    bootstrap["blocks"][bootstrap["index_block"]]["bytes"] = MAX_BLOCK_BYTES + 1
    replacement = base64.b64encode(json.dumps(bootstrap).encode()).decode()
    html = html[: match.start(1)] + replacement + html[match.end(1) :]
    with pytest.raises(ValueError, match="invalid block length"):
        AUDIT.decode_html(html.encode())


@pytest.mark.parametrize("fault", ["schema", "reference", "parent_cycle", "data_cycle"])
def test_export_entry_rejects_invalid_graphs(payload, tmp_path, capsys, fault):
    if fault == "schema":
        payload["schema_version"] = "unsupported-version"
    elif fault == "reference":
        payload["ir"]["tensors"][0]["consumers"] = ["absent"]
    elif fault == "parent_cycle":
        payload["ir"]["nodes"][2]["parent_id"] = "linear"
    else:
        payload["ir"]["tensors"][0]["producer"] = "matmul"
    source = tmp_path / "input.json"
    source.write_text(json_text(payload))
    assert EXPORT.main([str(source), "--output-dir", str(tmp_path / "out")]) == 2
    assert json.loads(capsys.readouterr().err)["error"] == "invalid_contract"
    assert not (tmp_path / "out").exists()


def test_export_rejects_oversize_input_without_publication(tmp_path, monkeypatch, capsys):
    assert EXPORT.MAX_INPUT_BYTES == MAX_INPUT_BYTES == 256 * 1024 * 1024
    monkeypatch.setattr(EXPORT, "MAX_INPUT_BYTES", 128)
    source = tmp_path / "input.json"
    source.write_bytes(b" " * 129)
    assert EXPORT.main([str(source), "--output-dir", str(tmp_path / "out")]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert not (tmp_path / "out").exists()


def test_export_rejects_input_changed_during_read(tmp_path, monkeypatch, capsys):
    values = iter(["a" * 64, "b" * 64])
    monkeypatch.setattr(EXPORT, "input_hash", lambda _: next(values))
    source = ROOT / "tests/fixtures/synthetic_decode.json"
    assert EXPORT.main([str(source), "--output-dir", str(tmp_path / "out")]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "invalid_input"}
    assert not (tmp_path / "out").exists()


def test_write_failure_does_not_publish_half_bundle_or_delete_other_files(
    payload, tmp_path, monkeypatch
):
    original_open = Path.open
    keep = tmp_path / "keep.txt"
    keep.write_text("unrelated")
    files = build_bundle(Artifact.model_validate(payload), input_sha256="a" * 64)

    def fail(self, mode="r", *args, **kwargs):
        if self.name == "nodes.csv" and mode == "xb":
            raise OSError("simulated disk write failure")
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    with pytest.raises(OSError, match="disk write failure"):
        write_bundle(tmp_path / "out", files)
    assert list(tmp_path.iterdir()) == [keep]
    assert keep.read_text() == "unrelated"
