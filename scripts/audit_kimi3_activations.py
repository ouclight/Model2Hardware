"""Export a read-only C8 cross-layer precision/linear-backend evidence report."""

import argparse
import csv
import io
from pathlib import Path
from typing import Any

from model2hardware.activation_analysis import audit_activations
from model2hardware.cli import json_text, load_artifact, write_output


def audit_csv(report: dict[str, Any]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["record_kind", "node_id", "details_json"])
    writer.writerow(
        ["context", "", json_text({k: v for k, v in report.items() if k != "layers"}).strip()]
    )
    for row in report["layers"]:
        writer.writerow(["layer", row["node_id"], json_text(row).strip()])
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    report = audit_activations(load_artifact(args.input))
    write_output(args.output, json_text(report))
    write_output(args.csv, audit_csv(report))
    print(json_text(report["summary"]), end="")


if __name__ == "__main__":
    main()
