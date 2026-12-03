"""Apply accepted R01-R13 to a separate KDA developer audit, not product metrics."""

import argparse
import csv
import io
from pathlib import Path
from typing import Any

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.runtime_baseline import DEFAULT_PROFILE, audit_kimi3_baseline
from model2hardware.snapshots import DEFAULT_MANIFEST


def audit_csv(report: dict[str, Any]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["profile_id", "profile_sha256", "record_kind", "node_id", "details_json"])
    for key in ("states", "optional_copies", "recurrence_boundaries"):
        for row in report[key]:
            writer.writerow(
                [
                    report["profile"]["profile_id"],
                    report["profile_sha256"],
                    key,
                    row["node_id"],
                    json_text(row).strip(),
                ]
            )
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    artifact = load_artifact(args.input)
    report = audit_kimi3_baseline(
        artifact,
        sources_root=args.sources_root,
        manifest_path=args.manifest,
        profile_path=args.profile,
    )
    write_output(args.output, json_text(report))
    write_output(args.csv, audit_csv(report))
    print(json_text(report["summary"]), end="")


if __name__ == "__main__":
    main()
