"""Export F03-A or F03-B evidence without changing the supplied Artifact."""

import argparse
import csv
import io
from pathlib import Path

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.mla_analysis import audit_mla
from model2hardware.mla_memory import audit_memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--memory-wheel", type=Path, help="Run F03-B using the pinned FlashInfer wheel as data"
    )
    args = parser.parse_args()
    artifact = load_artifact(args.input)
    report = audit_memory(artifact, args.memory_wheel) if args.memory_wheel else audit_mla(artifact)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(report["layers"][0]), lineterminator="\n")
    writer.writeheader()
    for row in report["layers"]:
        writer.writerow({**row, "header": json_text(row["header"]).strip()})
    write_output(args.output, json_text(report))
    write_output(args.csv, stream.getvalue())
    print(json_text(report["summary"]), end="")


if __name__ == "__main__":
    main()
