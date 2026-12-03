"""Developer-only checkpoint binding audit; no change to the product JSON schema."""

import argparse
import csv
import io
from pathlib import Path
from typing import Any

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.scenarios import MODEL_COMMIT, MODEL_REPOSITORY
from model2hardware.snapshots import DEFAULT_MANIFEST, load_kimi3_sources
from model2hardware.weight_binding import bind_checkpoint


def audit_csv(report: dict[str, Any]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "tensor_id",
            "status",
            "checkpoint_bytes",
            "checkpoint_known_bytes",
            "runtime_capacity_bytes",
            "runtime_reason",
            "logical_shape",
            "transform",
            "checkpoint_parts",
            "header_paths",
            "missing_names",
        ]
    )
    for row in report["bindings"]:
        writer.writerow(
            [
                row["tensor_id"],
                row["status"],
                row["checkpoint_bytes"],
                row["checkpoint_known_bytes"],
                row["runtime_capacity_bytes"],
                row["runtime_reason"],
                json_text(row["logical_shape"]).strip(),
                row["transform"],
                json_text(row["parts"]).strip(),
                json_text(row["header_paths"]).strip(),
                json_text(row["missing_names"]).strip(),
            ]
        )
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    artifact = load_artifact(args.input)
    sources = load_kimi3_sources(args.sources_root, args.manifest)
    if (
        artifact.purpose != "model_analysis"
        or artifact.snapshot is None
        or artifact.snapshot.repository != MODEL_REPOSITORY
        or artifact.snapshot.commit != MODEL_COMMIT
        or artifact.snapshot != sources.snapshot
    ):
        raise ValueError("audit requires the current fixed snapshot and header inventory")
    assert sources.checkpoint is not None
    urls = {f.path: f.url for f in sources.snapshot.code_sources[0].files}
    report = bind_checkpoint(artifact.ir, sources.text_config, sources.checkpoint, urls)
    report["model_commit"] = MODEL_COMMIT
    report["scenario_id"] = artifact.scenario.id
    write_output(args.output, json_text(report))
    write_output(args.csv, audit_csv(report))
    print(json_text(report["summary"]), end="")


if __name__ == "__main__":
    main()
