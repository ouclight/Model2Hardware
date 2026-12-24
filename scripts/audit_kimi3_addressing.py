"""Offline F06-C addressing reconciliation against the explicit v5 product."""

import argparse
import csv
import io
from pathlib import Path

from model2hardware.addressing import audit
from model2hardware.cli import json_text, load_artifact, write_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.csv.resolve() == args.output.resolve():
        parser.error("JSON and CSV require distinct paths")
    report = audit(load_artifact(args.input), args.sources_root)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(report["accesses"][0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["accesses"])
    write_output(args.output, json_text(report))
    write_output(args.csv, buf.getvalue())
    print(json_text(report["summary"]))


if __name__ == "__main__":
    main()
