"""Deterministic offline bundles; no upstream code execution or model recomputation."""

import base64
import gzip
import hashlib
import io
import os
import platform
import tempfile
import zlib
from pathlib import Path
from typing import Any

from model2hardware._data_guide import data_guide
from model2hardware._learning_content import OPERATOR_NOTES
from model2hardware._module_lessons import module_lessons
from model2hardware._playback import playback
from model2hardware._report_assets import CSS, HTML_BODY, SCRIPT
from model2hardware.cli import json_text
from model2hardware.contracts import Artifact
from model2hardware.exports import nodes_csv
from model2hardware.learning import build_lessons
from model2hardware.presentation import (
    EDGE_LIMIT,
    PAGE_SIZE,
    VIEW_VERSION,
    Presentation,
    build_presentation,
    compact_json,
)

EXPORT_VERSION = "m3-export-2-experimental"
TARGET_CHUNK_BYTES = 256 * 1024
MAX_BLOCK_BYTES = 8 * 1024 * 1024
FILES = frozenset({"analysis.json", "nodes.csv", "report.html", "export_manifest.json"})


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Blocks:
    """Fixed gzip headers and a bounded, independently verifiable block format."""

    def __init__(self) -> None:
        self.encoded: dict[str, str] = {}
        self.metadata: dict[str, dict[str, Any]] = {}

    def add(self, raw: bytes) -> str:
        if len(raw) > MAX_BLOCK_BYTES:
            raise ValueError("presentation block exceeds 8 MiB")
        stream = io.BytesIO()
        with gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0, compresslevel=6) as f:
            f.write(raw)
        packed = stream.getvalue()
        if gzip.decompress(packed) != raw:
            raise ValueError("export compression verification failed")
        key = f"block-{len(self.encoded):06d}"
        self.encoded[key] = base64.b64encode(packed).decode("ascii")
        self.metadata[key] = {
            "bytes": len(raw),
            "sha256": sha256(raw),
            "gzip_bytes": len(packed),
            "gzip_sha256": sha256(packed),
        }
        return key


def _view_blocks(presentation: Presentation, blocks: Blocks) -> str:
    # Keep navigation lazy as well: the real graph's navigation alone is >5 MiB.
    for key, navigation in presentation.index.pop("nodes").items():
        presentation.records["node"][key]["navigation"] = navigation
    catalog: dict[str, list[dict[str, str]]] = {}
    for kind, records in sorted(presentation.records.items()):
        catalog[kind] = []
        pending: dict[str, Any] = {}
        size = 2

        def flush(pending: dict[str, Any] = pending, kind: str = kind) -> None:
            if pending:
                keys = list(pending)
                catalog[kind].append(
                    {
                        "first": keys[0],
                        "last": keys[-1],
                        "block": blocks.add(compact_json(pending)),
                    }
                )
                pending.clear()

        for key in sorted(records, key=lambda item: item.encode("utf-16-be")):
            item_size = len(compact_json(key)) + len(compact_json(records[key])) + 2
            if pending and size + item_size > TARGET_CHUNK_BYTES:
                flush()
                size = 2
            pending[key] = records[key]
            size += item_size
        flush()
    presentation.index["catalog"] = catalog
    return blocks.add(compact_json(presentation.index))


def _layer_guide(lessons: dict[str, Any]) -> dict[str, Any] | None:
    """Group only verified D02 steps; never infer types by parsing translated labels."""
    chapters = lessons["chapters"]
    rows = chapters["layers"]["steps"]
    expected = ["A", "B", "B", "C"] + ["B", "B", "B", "C"] * 22 + ["C"]
    if [r["node_ids"][0] for r in rows] != chapters["decode"]["steps"][2]["node_ids"]:
        return None
    kinds = {("kda", "dense"): "A", ("kda", "moe"): "B", ("mla", "moe"): "C"}
    descriptions: dict[str, Any] = {}
    layers = []
    for row in rows:
        key, attention, ffn, *boundary = row["node_ids"]
        chapter = chapters[key]
        if chapter["status"] != "bound":
            return None
        steps = chapter["steps"]
        att, feed = steps[1], steps[4]
        kind = kinds.get((att["template"], feed["template"]))
        if not kind or att["node_ids"] != [attention] or feed["node_ids"] != [ffn]:
            return None
        concept = "MLA" if att["template"] == "mla" else "KDA"
        shared = {
            "attention": lessons["glossary"][concept] + att["text"],
            "ffn": feed["text"],
        }
        if descriptions.setdefault(kind, shared) != shared:
            return None
        layers.append({"id": key, "kind": kind, "block": bool(boundary)})
    if [layer["kind"] for layer in layers] != expected:
        return None
    return {"layers": layers, "types": descriptions}


def _projections(lessons: dict[str, Any]) -> dict[str, Any]:
    """Reference verified Q records. Values, shapes and reasons stay in the lazy catalog."""
    chapters = lessons["chapters"]
    projections = {}
    for number, layer in enumerate(chapters["layers"]["steps"], start=1):
        layer_id, attention = layer["node_ids"][:2]
        key = attention + ".q_proj"
        chapter = chapters.get(key)
        if not chapter or chapter["status"] != "bound":
            continue
        q, product = chapter["steps"]
        if q["node_ids"] != [key] or product["node_ids"] != [key]:
            continue
        projections[key] = {
            "number": number,
            "layer": layer_id,
            "tensors": q["tensor_ids"],
            "metrics": q["metric_names"],
            "explanation": q["text"],
            "product": product["text"],
            "sources": [q["source"], product["source"]],
        }
    return projections


def learning_home(artifact: Artifact) -> dict[str, Any] | None:
    """Ship the validated overview and optional layer guide without the full lesson tree."""
    lessons = build_lessons(artifact)
    chapter = lessons.get("chapters", {}).get("decode")
    if not chapter or chapter["status"] != "bound":
        return None
    steps = chapter["steps"]
    guide = _layer_guide(lessons)
    targets = {key for step in steps for key in step["node_ids"]}
    labels = {
        node.id: (
            f"第 {node.layer_indices[0] + 1} 层 · {node.label}"
            if node.kind == "layer_group"
            else node.label
        )
        for node in artifact.ir.nodes
        if node.id in targets
    }
    home = {
        "version": lessons["version"],
        "steps": steps,
        "labels": labels,
        "glossary": lessons["glossary"],
        "layer_guide": guide,
        "data": data_guide(artifact, guide),
        "operator_notes": dict(OPERATOR_NOTES),
        "projections": _projections(lessons),
        "modules": module_lessons(artifact, lessons),
    }
    home["playback"] = playback(artifact, home)
    return home


def build_bundle(artifact: Artifact, *, input_sha256: str) -> dict[str, bytes]:
    """Export existing normalized JSON/CSV bytes alongside a lazy presentation."""
    return _build_bundle(artifact, input_sha256=input_sha256, comparison=None)


def _build_bundle(
    artifact: Artifact, *, input_sha256: str, comparison: dict[str, Any] | None
) -> dict[str, bytes]:
    if len(input_sha256) != 64 or any(c not in "0123456789abcdef" for c in input_sha256):
        raise ValueError("input hash must be a lowercase SHA-256")
    files = {
        "analysis.json": json_text(artifact.model_dump(mode="json")).encode("utf-8"),
        "nodes.csv": nodes_csv(artifact).encode("utf-8"),
    }
    blocks = Blocks()
    index_block = _view_blocks(build_presentation(artifact), blocks)
    downloads = {}
    for name, raw in files.items():
        downloads[name] = {
            "bytes": len(raw),
            "sha256": sha256(raw),
            "blocks": [
                blocks.add(raw[start : start + MAX_BLOCK_BYTES])
                for start in range(0, len(raw), MAX_BLOCK_BYTES)
            ],
        }
    bootstrap = {
        "export_version": EXPORT_VERSION,
        "input_sha256": input_sha256,
        "index_block": index_block,
        "blocks": blocks.metadata,
        "downloads": downloads,
        "max_block_bytes": MAX_BLOCK_BYTES,
    }
    home = learning_home(artifact)
    if comparison is not None:
        if (
            home is None
            or comparison["plan"] != artifact.scenario.analysis_plan
            or comparison["baseline_sha256"] != input_sha256
            or sha256(files["analysis.json"]) != input_sha256
        ):
            raise ValueError("history comparison does not match the canonical baseline")
        home["history_json"] = compact_json(comparison).decode("utf-8")
    if home is not None:
        bootstrap["learning_block"] = blocks.add(compact_json(home))
    script_hash = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
    style_hash = base64.b64encode(hashlib.sha256(CSS.encode()).digest()).decode()
    csp = (
        "default-src 'none'; connect-src 'none'; object-src 'none'; base-uri 'none'; "
        "form-action 'none'; img-src 'none'; "
        f"script-src 'sha256-{script_hash}'; style-src 'sha256-{style_hash}'"
    )
    data_tags = "\n".join(
        f'<script type="application/octet-stream" id="{key}">{encoded}</script>'
        for key, encoded in blocks.encoded.items()
    )
    prefix = (
        '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
        "<title>Model2Hardware · Decode 工作负载分析</title>"
        f"<style>{CSS}</style></head><body>{HTML_BODY}"
    )
    # The renderer can reconstruct the exact original file without fetching file://,
    # serializing a mutated DOM, or recursively embedding the report in itself.
    bootstrap["html_prefix"] = prefix
    bootstrap_b64 = base64.b64encode(compact_json(bootstrap)).decode("ascii")
    html = (
        prefix
        + f'<script type="application/octet-stream" id="bootstrap">{bootstrap_b64}</script>\n'
        f"{data_tags}\n<script>{SCRIPT}</script></body></html>\n"
    )
    files["report.html"] = html.encode("utf-8")
    manifest = {
        "export_version": EXPORT_VERSION,
        "view_version": VIEW_VERSION,
        "schema_version": artifact.schema_version,
        "input_sha256": input_sha256,
        "formula_version": None if artifact.analysis is None else artifact.analysis.formula_version,
        "snapshot": None
        if artifact.snapshot is None
        else artifact.snapshot.model_dump(mode="json"),
        "semantic_coverage": artifact.semantic_coverage,
        "purpose": artifact.purpose,
        "analysis_completeness": None
        if artifact.analysis is None
        else artifact.analysis.completeness,
        "python_version": platform.python_version(),
        "zlib_version": zlib.ZLIB_RUNTIME_VERSION,
        "template_sha256": sha256((HTML_BODY + CSS + SCRIPT).encode("utf-8")),
        "layout": {"page_size": PAGE_SIZE, "edge_limit": EDGE_LIMIT},
        "files": {name: {"bytes": len(raw), "sha256": sha256(raw)} for name, raw in files.items()},
        "browser_verification": "not_recorded",
        "visual_acceptance": "requires_human_review",
    }
    files["export_manifest.json"] = json_text(manifest).encode("utf-8")
    return files


def write_bundle(directory: Path, files: dict[str, bytes]) -> None:
    """Publish a complete new directory, or verify an identical existing bundle."""
    if set(files) != FILES:
        raise ValueError("bundle must contain exactly the four export files")
    target = directory.absolute()
    if any(path.is_symlink() for path in (target, *target.parents)):
        raise OSError("refusing symlink output path")
    if target.exists():
        if not target.is_dir() or {p.name for p in target.iterdir()} != FILES:
            raise OSError("existing output is not a complete export directory")
        for name, raw in files.items():
            path = target / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != len(raw):
                raise OSError("refusing to replace different output content")
            if path.read_bytes() != raw:
                raise OSError("refusing to replace different output content")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".m3-export-", dir=target.parent) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        for name in sorted(files):
            with (staged / name).open("xb") as stream:
                stream.write(files[name])
        if target.exists() or target.is_symlink():
            raise OSError("output appeared during export; refusing to replace it")
        os.rename(staged, target)
