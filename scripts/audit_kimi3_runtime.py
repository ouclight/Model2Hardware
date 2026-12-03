"""Export conditional layouts and logical access boundaries; never select a backend."""

import argparse
import csv
import io
from pathlib import Path
from typing import Any

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.runtime_layout import plan_kimi3_runtime
from model2hardware.snapshots import DEFAULT_MANIFEST, load_kimi3_sources


def audit_csv(report: dict[str, Any]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["record_kind", "node_id", "details_json"])
    for key in ("layouts", "access_plans", "conditional_boundaries"):
        for row in report[key]:
            writer.writerow([key, row["node_id"], json_text(row).strip()])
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
    if artifact.purpose != "model_analysis" or artifact.snapshot != sources.snapshot:
        raise ValueError("runtime audit requires the current fixed model/source inventory")
    urls = {f.path: f.url for f in sources.snapshot.code_sources[0].files}
    plan = plan_kimi3_runtime(artifact.ir, sources.text_config, urls)
    plan.report["model_commit"] = sources.snapshot.commit
    plan.report["scenario_id"] = artifact.scenario.id
    plan.report["source_files"] = [
        f.model_dump(mode="json") for f in sources.snapshot.code_sources[0].files
    ]
    write_output(args.output, json_text(plan.report))
    write_output(args.csv, audit_csv(plan.report))
    print(json_text(plan.report["summary"]), end="")


if __name__ == "__main__":
    main()
