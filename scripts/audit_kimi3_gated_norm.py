"""Export F04-A KDA gated Norm evidence without modifying the Artifact."""

import argparse
import csv
import io
from pathlib import Path

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.gated_norm_analysis import audit_gated_norm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    artifact = load_artifact(args.input)
    report = audit_gated_norm(artifact)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(report["layers"][0]), lineterminator="\n")
    writer.writeheader()
    for row in report["layers"]:
        writer.writerow(row)
    write_output(args.output, json_text(report))
    write_output(args.csv, stream.getvalue())
    print(json_text(report["summary"]), end="")


if __name__ == "__main__":
    main()
