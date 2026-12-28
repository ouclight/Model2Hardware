import base64
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

from model2hardware._report_assets import CSS, SCRIPT
from model2hardware.cli import json_text
from model2hardware.contracts import Artifact
from model2hardware.exports import nodes_csv
from model2hardware.report_bundle import (
    FILES,
    MAX_BLOCK_BYTES,
    Blocks,
    build_bundle,
    sha256,
    write_bundle,
)

ROOT = Path(__file__).resolve().parents[1]


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = {}
        self.executables = []
        self.csp = None
        self.current = None
        self.attributes = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.attributes.append((tag, attributes))
        if tag == "meta" and attributes.get("http-equiv") == "Content-Security-Policy":
            self.csp = attributes["content"]
        if tag == "script":
            self.current = attributes.get("id", "executable")
            if self.current == "executable":
                self.executables.append("")
            else:
                self.blocks[self.current] = ""

    def handle_data(self, data):
        if self.current == "executable":
            self.executables[-1] += data
        elif self.current is not None:
            self.blocks[self.current] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


def decode_report(html):
    parsed = ReportParser()
    parsed.feed(html.decode("utf-8"))
    bootstrap = json.loads(base64.b64decode(parsed.blocks["bootstrap"], validate=True))
    raw = {}
    for key, meta in bootstrap["blocks"].items():
        packed = base64.b64decode(parsed.blocks[key], validate=True)
        assert len(packed) == meta["gzip_bytes"]
        assert sha256(packed) == meta["gzip_sha256"]
        raw[key] = gzip.decompress(packed)
        assert len(raw[key]) == meta["bytes"]
        assert sha256(raw[key]) == meta["sha256"]
    index = json.loads(raw[bootstrap["index_block"]])
    records = {}
    for kind, ranges in index["catalog"].items():
        records[kind] = {}
        for span in ranges:
            values = json.loads(raw[span["block"]])
            keys = sorted(values, key=lambda key: key.encode("utf-16-be"))
            assert (keys[0], keys[-1]) == (span["first"], span["last"])
            assert not (records[kind].keys() & values.keys())
            records[kind].update(values)
    return parsed, bootstrap, raw, index, records


def bundle(payload):
    return build_bundle(Artifact.model_validate(payload), input_sha256="a" * 64)


def test_determinism_roundtrip_and_manifest(payload):
    files = bundle(payload)
    assert files == bundle(payload)
    assert set(files) == FILES
    parsed, bootstrap, raw, index, records = decode_report(files["report.html"])
    assert "nodes" not in index  # Navigation is lazy, not part of the startup payload.
    assert len(records["node"]) == 5
    assert records["node"]["linear"]["navigation"]["children"] == ["matmul"]
    assert set(records["tensor"]) == {"x", "w", "y"}
    for name, meta in bootstrap["downloads"].items():
        downloaded = b"".join(raw[key] for key in meta["blocks"])
        assert downloaded == files[name]
        assert sha256(downloaded) == meta["sha256"]
    artifact = Artifact.model_validate(payload)
    assert files["analysis.json"] == json_text(artifact.model_dump(mode="json")).encode()
    assert files["nodes.csv"] == nodes_csv(artifact).encode()
    manifest = json.loads(files["export_manifest.json"])
    assert "export_manifest.json" not in manifest["files"]
    for name, meta in manifest["files"].items():
        assert meta == {"bytes": len(files[name]), "sha256": sha256(files[name])}
    assert manifest["input_sha256"] == "a" * 64
    assert manifest["browser_verification"] == "not_recorded"
    assert parsed.executables == [SCRIPT]


def test_injection_is_only_data_and_csp_hashes_match(payload):
    attack = '</script><script>alert("x")</script><img src="https://evil.invalid/">'
    payload["ir"]["nodes"][-1]["label"] = attack
    payload["ir"]["nodes"][-1]["evidence"][0]["reference"] = "javascript:alert(1)"
    files = bundle(payload)
    parsed, _, _, _, records = decode_report(files["report.html"])
    assert attack.encode() not in files["report.html"]
    assert records["node"]["matmul"]["node"]["label"] == attack
    assert parsed.executables == [SCRIPT]
    for content in (SCRIPT, CSS):
        digest = base64.b64encode(hashlib.sha256(content.encode()).digest()).decode()
        assert f"'sha256-{digest}'" in parsed.csp
    assert "connect-src 'none'" in parsed.csp
    for _, attributes in parsed.attributes:
        assert not any(key.lower().startswith("on") for key in attributes)
        assert "src" not in attributes
    assert "innerHTML" not in SCRIPT
    assert "eval(" not in SCRIPT
    assert "fetch(" not in SCRIPT
    assert "textContent" in SCRIPT


def test_html_download_recipe_reconstructs_exact_bytes_without_dom_serialization(payload):
    files = bundle(payload)
    parsed, bootstrap, _, _, _ = decode_report(files["report.html"])
    parts = [bootstrap["html_prefix"]]
    for key in ["bootstrap", *sorted(bootstrap["blocks"])]:
        parts.append(
            f'<script type="application/octet-stream" id="{key}">{parsed.blocks[key]}</script>\n'
        )
    parts.append(f"<script>{parsed.executables[0]}</script></body></html>\n")
    assert "".join(parts).encode() == files["report.html"]
    assert "document.currentScript.textContent" in SCRIPT
    assert "outerHTML" not in SCRIPT


def test_utf16_ranges_and_small_chunks(payload, monkeypatch):
    monkeypatch.setattr("model2hardware.report_bundle.TARGET_CHUNK_BYTES", 128)
    for key in ("node.Z", "node.z", "__proto__", "constructor"):
        payload["ir"]["nodes"].append(
            {
                **payload["ir"]["nodes"][-1],
                "id": key,
                "label": "中文😀\ue000",
            }
        )
    _, _, _, index, records = decode_report(bundle(payload)["report.html"])
    firsts = [span["first"] for span in index["catalog"]["node"]]
    assert firsts == sorted(firsts, key=lambda key: key.encode("utf-16-be"))
    assert len(records["node"]) == 9
    assert records["node"]["__proto__"]["node"]["id"] == "__proto__"


def test_gzip_limit_headers_and_roundtrip():
    one, two = Blocks(), Blocks()
    key = one.add(b"\x00exact\xff" * 100)
    assert two.add(b"\x00exact\xff" * 100) == key
    assert one.encoded == two.encoded
    data = base64.b64decode(one.encoded[key])
    assert data[3] == 0  # No filename/comment flag.
    assert data[4:8] == b"\0\0\0\0"
    with pytest.raises(ValueError, match="8 MiB"):
        one.add(b"x" * (MAX_BLOCK_BYTES + 1))


def test_large_record_rejected_not_truncated(payload, monkeypatch):
    monkeypatch.setattr("model2hardware.report_bundle.MAX_BLOCK_BYTES", 1024)
    payload["ir"]["nodes"][-1]["label"] = "x" * 2048
    with pytest.raises(ValueError, match="block exceeds"):
        bundle(payload)


def test_publish_and_identical_repeat(payload, tmp_path):
    files = bundle(payload)
    target = tmp_path / "new" / "report"
    write_bundle(target, files)
    before = {name: (target / name).stat().st_mtime_ns for name in files}
    write_bundle(target, files)
    assert {p.name for p in target.iterdir()} == FILES
    assert {name: (target / name).stat().st_mtime_ns for name in files} == before
    assert not list(target.parent.glob(".m3-export-*"))


@pytest.mark.parametrize("conflict", ["different", "extra", "empty", "file", "symlink"])
def test_no_overwrite_or_partial_publication(payload, tmp_path, conflict):
    files = bundle(payload)
    target = tmp_path / "report"
    if conflict == "file":
        target.write_text("keep", encoding="utf-8")
    elif conflict == "symlink":
        destination = tmp_path / "elsewhere"
        destination.mkdir()
        target.symlink_to(destination, target_is_directory=True)
    elif conflict == "empty":
        target.mkdir()
    else:
        write_bundle(target, files)
        if conflict == "different":
            (target / "analysis.json").write_text("keep", encoding="utf-8")
        else:
            (target / "extra.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(OSError):
        write_bundle(target, files)
    if conflict == "different":
        assert (target / "analysis.json").read_text() == "keep"
    assert not list(tmp_path.glob(".m3-export-*"))


def test_symlink_file_and_parent_refused(payload, tmp_path):
    files = bundle(payload)
    target = tmp_path / "report"
    write_bundle(target, files)
    (target / "analysis.json").rename(tmp_path / "saved.json")
    (target / "analysis.json").symlink_to(tmp_path / "saved.json")
    with pytest.raises(OSError):
        write_bundle(target, files)
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        write_bundle(alias / "child", files)


def test_failed_publish_cleans_only_own_temp_directory(payload, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("test publication failure")

    monkeypatch.setattr("model2hardware.report_bundle.os.rename", fail)
    with pytest.raises(OSError):
        write_bundle(tmp_path / "report", bundle(payload))
    assert list(tmp_path.iterdir()) == []


def test_unknown_bundle_files_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "out", {"extra": b"data"})


def test_javascript_syntax_only_not_browser_acceptance():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable; this is only an optional syntax check")
    result = subprocess.run([node, "--check"], input=SCRIPT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def svg_helpers(expression):
    """Exercise the shipped JS helpers, not a Python reimplementation or pixels."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable; SVG DOM checks also run in the isolated browser smoke")
    helpers = SCRIPT[SCRIPT.index("  function svg(") : SCRIPT.index("  async function inspect(")]
    mock_dom = """
    var ns = 'http://www.w3.org/2000/svg';
    var document = {createElementNS: function(namespace, tag) {
      return {tag: tag, attributes: {}, children: [],
        setAttribute: function(key, value) {this.attributes[key] = String(value);},
        appendChild: function(child) {this.children.push(child);}};
    }};
    """
    result = subprocess.run(
        [node],
        input=mock_dom + helpers + "\nprocess.stdout.write(JSON.stringify(" + expression + "));",
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ({"x": 40, "y": 70}, {"x": 340, "y": 70}, [294, 92, 336, 92]),
        ({"x": 340, "y": 70}, {"x": 40, "y": 70}, [336, 92, 294, 92]),
        ({"x": 40, "y": 70}, {"x": 40, "y": 180}, [165, 118, 165, 176]),
        ({"x": 40, "y": 180}, {"x": 40, "y": 70}, [165, 176, 165, 118]),
        (None, None, [20, 30, 20, 470]),
    ],
)
def test_arrow_coordinates_follow_direction_and_clear_node_borders(a, b, expected):
    line = svg_helpers(f"edgeCoordinates({json.dumps(a)}, {json.dumps(b)}, 500)")
    assert [line[key] for key in ("x1", "y1", "x2", "y2")] == pytest.approx(expected)


@pytest.mark.parametrize("kind", ["data", "control"])
@pytest.mark.parametrize("before,after", [("a", "b"), (None, "b"), ("a", "off-page")])
def test_svg_edges_have_end_markers_and_preserve_original_relations(kind, before, after):
    edge = {"kind": kind, "before": before, "after": after, "relation_ids": ["r1", "r2"]}
    positions = {"a": {"x": 40, "y": 70}, "b": {"x": 340, "y": 180}}
    line, definitions = svg_helpers(
        f"[directedEdge({json.dumps(edge)}, {json.dumps(positions)}, 500), edgeDefinitions()]"
    )
    assert line["tag"] == "line"
    assert json.loads(line["children"][0]["textContent"]) == edge
    attributes = line["attributes"]
    assert attributes["marker-end"] == f"url(#m3-arrow-{kind})"
    assert "marker-start" not in attributes
    marker = next(m for m in definitions["children"] if m["attributes"]["id"] == f"m3-arrow-{kind}")
    assert marker["tag"] == "marker"
    assert marker["attributes"]["orient"] == "auto"
    assert marker["attributes"]["markerUnits"] == "userSpaceOnUse"
    assert marker["attributes"]["refX"] == "11"
    assert marker["children"][0]["attributes"]["d"] == "M0,-5 L11,0 L0,5 Z"
    start = [float(attributes[key]) for key in ("x1", "y1")]
    end = [float(attributes[key]) for key in ("x2", "y2")]
    if before is None:
        assert start == [20, 30]
    else:
        # card is 250x44 at (40, 70): right edge x=290, bottom edge y=114
        assert start[0] > 289 or start[1] > 113
    if after == "off-page":
        assert end == [20, 470]
    else:
        # card b is 250x44 at (340, 180): left edge x=340, top edge y=180
        assert end[0] < 341 or end[1] < 181


@pytest.mark.parametrize(
    "content,error",
    [
        ('{"a":1,"a":2}', "invalid_input"),
        ('{"bad":NaN}', "invalid_input"),
        ("{}", "invalid_contract"),
        ("not json", "invalid_input"),
    ],
)
def test_developer_script_rejects_bad_input(tmp_path, content, error):
    path = tmp_path / "input.json"
    path.write_text(content, encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/export_m3.py"),
            str(path),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert json.loads(result.stderr) == {"error": error}
    assert not (tmp_path / "out").exists()


def test_developer_script_success_and_errors(tmp_path):
    command = [sys.executable, str(ROOT / "scripts/export_m3.py")]
    missing_arg = subprocess.run(command, capture_output=True, text=True)
    assert missing_arg.returncode == 2
    assert json.loads(missing_arg.stderr) == {"error": "invalid_arguments"}
    missing_file = subprocess.run(
        command + [str(tmp_path / "absent"), "--output-dir", str(tmp_path / "out")],
        capture_output=True,
        text=True,
    )
    assert missing_file.returncode == 3
    assert json.loads(missing_file.stderr) == {"error": "io_error"}
    good = command + [
        str(ROOT / "tests/fixtures/synthetic_decode.json"),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    result = subprocess.run(good, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["scope"] == "m3a_developer_preview"
    assert subprocess.run(good, capture_output=True).returncode == 0


def test_routed_edge_returns_an_orthogonal_path():
    edge = {"kind": "data", "before": "a", "after": "b", "relation_ids": ["r1"]}
    positions = {"a": {"x": 40, "y": 70}, "b": {"x": 340, "y": 300}}
    path = svg_helpers(f"routedEdge({json.dumps(edge)}, {json.dumps(positions)}, 500)")
    assert path["tag"] == "path"
    assert path["attributes"]["class"] == "edge data"
    assert path["attributes"]["marker-end"] == "url(#m3-arrow-data)"
    assert path["attributes"]["d"].startswith("M")


def test_rounded_path_uses_quadratic_corners():
    d = svg_helpers("roundedPath([{x:0,y:0},{x:0,y:100},{x:100,y:100}], 12)")
    assert d.startswith("M0 0")
    assert "Q" in d
    assert d.endswith("L100 100")


def test_optional_learning_block_is_data_only(payload, monkeypatch):
    plain = bundle(payload)
    assert "learning_block" not in decode_report(plain["report.html"])[1]
    data = {"title": "</script><script>alert(1)</script>"}
    monkeypatch.setattr("model2hardware.report_bundle.learning_home", lambda _: data)
    enriched = bundle(payload)
    assert enriched == bundle(payload)
    for name in ("analysis.json", "nodes.csv"):
        assert plain[name] == enriched[name]
    parsed, bootstrap, raw, _, _ = decode_report(enriched["report.html"])
    assert parsed.executables == [SCRIPT]
    assert data["title"].encode() not in enriched["report.html"]
    assert json.loads(raw[bootstrap["learning_block"]]) == data
