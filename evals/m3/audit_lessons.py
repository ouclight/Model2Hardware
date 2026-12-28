"""Run from the repo root against either full v20 Artifact. Emits a small audit receipt."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from model2hardware.cli import load_artifact
from model2hardware.learning import build_lessons


def audit(path: Path) -> dict:
    artifact = load_artifact(path)
    original = artifact.model_dump_json()
    result = build_lessons(artifact)
    assert artifact.model_dump_json() == original
    del original
    assert result == build_lessons(artifact)
    assert result["status"] == "available", result.get("reason")
    assert result["completeness"] == "partial" and result["semantic_coverage"] == "not_verified"
    chapters = result["chapters"]
    assert len(chapters) == 233
    assert [len(chapters[k]["steps"]) for k in result["route"]] == [6, 93, 6, 5, 2]
    nodes = {n.id for n in artifact.ir.nodes}
    tensors = {t.id for t in artifact.ir.tensors}
    counts = Counter()
    for key, chapter in chapters.items():
        assert chapter["status"] == "bound", (key, chapter)
        for step in chapter["steps"]:
            counts[step["template"]] += 1
            assert set(step["node_ids"]) <= nodes
            assert set(step.get("tensor_ids", [])) <= tensors
            assert set(step["terms"]) <= result["glossary"].keys()
            assert Path(step["source"]).is_file()
            assert "${" not in step["text"]
    assert [counts[t] for t in ("kda", "mla", "dense", "moe", "q", "matmul")] == [
        69,
        24,
        1,
        92,
        69,
        69,
    ]
    assert artifact.analysis
    statuses = Counter(
        (m.name, m.metric.status)
        for m in artifact.analysis.metrics
        if m.node_id.endswith(".attention.q_proj")
    )
    assert statuses == Counter(
        {
            (name, "known" if name in ("macs", "flops") else "incomplete"): 69
            for name in ("macs", "flops", "resident_capacity", "logical_read", "logical_write")
        }
    )
    return {
        "version": result["version"],
        "plan": result["plan"],
        "chapters": len(chapters),
        "steps": counts,
        "route": result["route"],
        "index_sha256": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
