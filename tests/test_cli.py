import json
import subprocess
import sys
from pathlib import Path

import pytest

from model2hardware.cli import json_text, main, write_output
from model2hardware.contracts import Artifact

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_decode.json"


def test_validate_and_deterministic_output(tmp_path, capsys):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert main(["validate", str(FIXTURE), "--output", str(first)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["scope"] == "structure_only"
    assert summary["semantic_coverage"] == "not_verified"
    assert main(["validate", str(first), "--output", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert main(["validate", str(FIXTURE), "--output", str(first)]) == 0
    assert first.read_bytes() == second.read_bytes()


def test_existing_different_file_preserved(tmp_path, capsys):
    output = tmp_path / "owned.json"
    write_output(output, "existing user content")
    assert main(["validate", str(FIXTURE), "--output", str(output)]) == 3
    assert json.loads(capsys.readouterr().err)["error"] == "io_error"
    assert output.read_text() == "existing user content"


def test_output_symlink_not_followed(tmp_path):
    existing = tmp_path / "existing.json"
    write_output(existing, "original")
    link = tmp_path / "link.json"
    link.symlink_to(existing)
    with pytest.raises(OSError):
        write_output(link, "original")


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        '{"schema_version": "a", "schema_version": "b"}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": 1e999}',
    ],
)
def test_bad_json(tmp_path, capsys, content):
    path = tmp_path / "bad.json"
    write_output(path, content)
    assert main(["validate", str(path)]) == 2
    assert json.loads(capsys.readouterr().err)["error"] in {"invalid_input", "invalid_contract"}


def test_invalid_contract_does_not_echo_payload(tmp_path, capsys, payload):
    payload["scenario"]["history_tokens"] = "private-like-input-test-only"
    source = tmp_path / "invalid.json"
    output = tmp_path / "absent.json"
    write_output(source, json_text(payload))
    assert main(["validate", str(source), "--output", str(output)]) == 2
    error = capsys.readouterr().err
    assert "private-like-input-test-only" not in error
    assert json.loads(error)["error"] == "invalid_contract"
    assert not output.exists()


def test_missing_input(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "missing.json")]) == 3
    assert json.loads(capsys.readouterr().err)["error"] == "io_error"


def test_unknown_operator_is_reported(tmp_path, capsys, payload):
    payload["ir"]["nodes"][-1].update(support="unsupported", unsupported_reason="未解析")
    source = tmp_path / "unsupported.json"
    write_output(source, json_text(payload))
    assert main(["validate", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["unsupported_node_ids"] == ["matmul"]


def test_schema_and_catalog(tmp_path, capsys):
    path = tmp_path / "schema.json"
    assert main(["schema", "--output", str(path)]) == 0
    assert json.loads(path.read_text()) == Artifact.model_json_schema()
    assert main(["catalog"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["catalog"]["records"] == []
    assert result["recommendation"]["status"] == "unavailable"


def test_module_entrypoint():
    result = subprocess.run(
        [sys.executable, "-m", "model2hardware", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "0.1.0.dev0"


def test_invalid_arguments_are_json(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["no-such-command"])
    assert exit_info.value.code == 2
    assert json.loads(capsys.readouterr().err)["error"] == "invalid_arguments"


def test_input_size_limit(monkeypatch, capsys):
    monkeypatch.setattr("model2hardware.cli.MAX_INPUT_BYTES", 32)
    assert main(["validate", str(FIXTURE)]) == 2
    assert json.loads(capsys.readouterr().err)["error"] == "invalid_input"


def test_graph_error_has_explanation(tmp_path, capsys, payload):
    payload["ir"]["tensors"][0]["storage_id"] = "missing"
    path = tmp_path / "broken.json"
    write_output(path, json_text(payload))
    assert main(["validate", str(path)]) == 2
    error = json.loads(capsys.readouterr().err)
    assert "missing storage" in error["issues"][0]["message"]
