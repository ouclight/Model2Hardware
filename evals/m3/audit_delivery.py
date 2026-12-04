"""Audit a trusted local M3 export and produce review excerpts, not model validation.

Developer-only entry; no product schema/CLI changes, network, or image inspection.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

from model2hardware.cli import MAX_INPUT_BYTES, json_text, load_artifact
from model2hardware.exports import nodes_csv
from model2hardware.presentation import build_presentation
from model2hardware.report_bundle import FILES, MAX_BLOCK_BYTES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class DataParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and attrs.get("type") == "application/octet-stream":
            self.current = attrs["id"]
            require(self.current not in self.blocks, "duplicate HTML block")
            self.blocks[self.current] = ""

    def handle_data(self, data):
        if self.current is not None:
            self.blocks[self.current] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


def decode_html(html):
    parser = DataParser()
    parser.feed(html.decode("utf-8"))
    bootstrap = json.loads(base64.b64decode(parser.blocks["bootstrap"], validate=True))
    require(set(parser.blocks) == {"bootstrap", *bootstrap["blocks"]}, "HTML block set mismatch")
    require(
        sum(meta["bytes"] for meta in bootstrap["blocks"].values()) <= 4 * MAX_INPUT_BYTES,
        "audit uncompressed data limit exceeded",
    )
    raw = {}
    for key, meta in bootstrap["blocks"].items():
        require(0 <= meta["bytes"] <= MAX_BLOCK_BYTES, "invalid block length")
        packed = base64.b64decode(parser.blocks[key], validate=True)
        require(len(packed) == meta["gzip_bytes"], "gzip length mismatch")
        require(digest(packed) == meta["gzip_sha256"], "gzip digest mismatch")
        with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
            value = stream.read(meta["bytes"] + 1)
        require(len(value) == meta["bytes"], "uncompressed length mismatch")
        require(digest(value) == meta["sha256"], "uncompressed digest mismatch")
        raw[key] = value
    index = json.loads(raw[bootstrap["index_block"]])
    records = {}
    for kind, spans in index["catalog"].items():
        records[kind] = {}
        previous = None
        for span in spans:
            values = json.loads(raw[span["block"]])
            keys = sorted(values, key=lambda key: key.encode("utf-16-be"))
            require(bool(keys), "empty catalog span")
            require((keys[0], keys[-1]) == (span["first"], span["last"]), "catalog bounds")
            require(
                previous is None or previous.encode("utf-16-be") < keys[0].encode("utf-16-be"),
                "overlapping catalog ranges",
            )
            require(not (records[kind].keys() & values.keys()), "duplicate record")
            records[kind].update(values)
            previous = keys[-1]
    downloads = {
        name: b"".join(raw[key] for key in info["blocks"])
        for name, info in bootstrap["downloads"].items()
    }
    for name, value in downloads.items():
        info = bootstrap["downloads"][name]
        require(len(value) == info["bytes"] and digest(value) == info["sha256"], "download digest")
    return bootstrap, index, records, downloads


def exact(value):
    if isinstance(value, dict):
        return {key: exact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [exact(item) for item in value]
    if value is None or isinstance(value, bool):
        return value
    return json.dumps(value, allow_nan=False) if isinstance(value, (int, float)) else value


def expand(value, evidence):
    if isinstance(value, dict):
        if set(value) == {"evidence_ref"}:
            return evidence[value["evidence_ref"]]
        return {key: expand(item, evidence) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item, evidence) for item in value]
    return value


def verify_records(artifact, index, records):
    original = artifact.model_dump(mode="json")
    evidence = records["evidence"]
    metrics = defaultdict(list)
    for number, row in enumerate((original["analysis"] or {}).get("metrics", [])):
        metrics[row["node_id"]].append((number, row))
    for kind, plural in (("node", "nodes"), ("tensor", "tensors"), ("storage", "storages")):
        source = original["ir"][plural]
        require(set(records[kind]) == {row["id"] for row in source}, f"{kind} record set")
        for row in source:
            shown = records[kind][row["id"]]
            field = shown if kind == "tensor" else shown[kind]
            require(expand(field, evidence) == exact(row), f"{kind} field roundtrip")
            if kind == "node":
                require(
                    expand(shown["metrics"], evidence) == exact([m for _, m in metrics[row["id"]]]),
                    "metric field roundtrip",
                )
    # Also compare every navigation/search/boundary/relationship record to the current
    # presentation implementation. This is a delivery check, NOT an independent formula oracle.
    expected = build_presentation(artifact)
    for key, navigation in expected.index.pop("nodes").items():
        expected.records["node"][key]["navigation"] = navigation
    require(records == expected.records, "presentation records differ from current implementation")
    require(
        {key: value for key, value in index.items() if key != "catalog"} == expected.index,
        "presentation summary differs",
    )
    return original, metrics


def review_items(original, metrics):
    nodes = original["ir"]["nodes"]
    selected = [n["id"] for n in nodes if n["kind"] in ("scenario", "phase")]
    selected += [
        n["id"]
        for n in nodes
        if n["kind"] == "layer_group" and n["layer_indices"] in ([0], [24], [92])
    ]
    for label in ("KDA", "MLA", "MoE", "AttnRes"):
        match = next((n for n in nodes if n["kind"] == "module" and label in n["label"]), None)
        if match:
            selected.append(match["id"])
    for predicate in (
        lambda n: n["kind"] == "operator" and n["support"] == "unsupported",
        lambda n: n["kind"] == "operator"
        and any(m["name"] == "flops" and m["metric"]["value"] for _, m in metrics[n["id"]]),
    ):
        match = next((n for n in nodes if predicate(n)), None)
        if match:
            selected.append(match["id"])
    items = []
    for number, node in enumerate(nodes):
        if node["id"] in selected:
            items.append(
                {
                    "kind": "node",
                    "id": node["id"],
                    "json_pointer": f"/ir/nodes/{number}",
                    "original": node,
                    "metrics": [
                        {"json_pointer": f"/analysis/metrics/{i}", "original": row}
                        for i, row in metrics[node["id"]]
                    ],
                }
            )
    tensors = original["ir"]["tensors"]
    for role in ("state_input", "state_output", "weight"):
        match = next(((i, t) for i, t in enumerate(tensors) if t["role"] == role), None)
        if match:
            number, tensor = match
            items.append(
                {
                    "kind": "tensor",
                    "id": tensor["id"],
                    "json_pointer": f"/ir/tensors/{number}",
                    "original": tensor,
                }
            )
    used = {t["storage_id"] for t in tensors}
    orphan = next(
        ((i, s) for i, s in enumerate(original["ir"]["storages"]) if s["id"] not in used), None
    )
    if orphan:
        number, storage = orphan
        items.append(
            {
                "kind": "storage",
                "id": storage["id"],
                "json_pointer": f"/ir/storages/{number}",
                "original": storage,
            }
        )
    return items


def audit(report_dir):
    require(
        not any(p.is_symlink() for p in (report_dir, *report_dir.absolute().parents)),
        "symlink report directory",
    )
    files = {}
    for name in sorted(FILES):
        path = report_dir / name
        require(path.is_file() and not path.is_symlink(), "missing or symlink report file")
        require(path.stat().st_size <= MAX_INPUT_BYTES, "report file exceeds audit limit")
        files[name] = path.read_bytes()
    manifest = json.loads(files["export_manifest.json"])
    require(set(manifest["files"]) == FILES - {"export_manifest.json"}, "manifest file set")
    for name, info in manifest["files"].items():
        require(
            info == {"bytes": len(files[name]), "sha256": digest(files[name])}, "manifest mismatch"
        )
    artifact = load_artifact(report_dir / "analysis.json")
    require(
        files["analysis.json"] == json_text(artifact.model_dump(mode="json")).encode(),
        "noncanonical JSON",
    )
    require(files["nodes.csv"] == nodes_csv(artifact).encode(), "CSV differs from Artifact export")
    bootstrap, index, records, downloads = decode_html(files["report.html"])
    require(
        downloads == {name: files[name] for name in ("analysis.json", "nodes.csv")},
        "embedded downloads differ",
    )
    require(bootstrap["input_sha256"] == manifest["input_sha256"], "input hash identity")
    original, metrics = verify_records(artifact, index, records)
    result = {
        "status": "delivery_data_verified",
        "scope": "m3c_developer_audit_not_model_validation",
        "html_sha256": digest(files["report.html"]),
        "analysis_sha256": digest(files["analysis.json"]),
        "files": {name: {"bytes": len(raw), "sha256": digest(raw)} for name, raw in files.items()},
        "counts": {kind: len(rows) for kind, rows in records.items()},
        "metrics": sum(len(rows) for rows in metrics.values()),
        "blocks": len(bootstrap["blocks"]),
        "orphan_storages": sum(not r["tensor_ids"] for r in records["storage"].values()),
        "checks": [
            "file_hashes",
            "bounded_block_decode",
            "canonical_downloads",
            "all_original_fields",
            "all_presentation_records",
        ],
        "visual_acceptance": "requires_human_review",
        "review_items": review_items(original, metrics),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="new audit JSON, outside report_dir"
    )
    args = parser.parse_args()
    try:
        require(not args.output.exists(), "audit output already exists")
        require(
            not any(p.is_symlink() for p in (args.output, *args.output.absolute().parents)),
            "symlink output",
        )
        require(
            args.report_dir.resolve() not in args.output.absolute().parents,
            "output must be outside report",
        )
        result = audit(args.report_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json_text(result))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json_text({"status": "audit_failed", "error_type": type(error).__name__}), end="")
        return 1
    print(json_text({key: value for key, value in result.items() if key != "review_items"}), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
