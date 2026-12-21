"""Export F01 conditional precision chains; no product backfill."""

import argparse
import csv
import io
from pathlib import Path
from typing import Any

from model2hardware.cli import json_text, write_output
from model2hardware.precision_chain import audit_precision_chain


def audit_csv(report: dict[str, Any]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["field", "value_json"])
    for key, value in report.items():
        writer.writerow([key, json_text(value).strip()])
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    report = audit_precision_chain()
    write_output(args.output, json_text(report))
    write_output(args.csv, audit_csv(report))
    print("F01 condition matrix exported; F01 remains incomplete")


if __name__ == "__main__":
    main()
