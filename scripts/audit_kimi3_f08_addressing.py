"""Export F08-D addressing evidence for a pinned F07-I04 artifact."""

import argparse
import csv
import io
from pathlib import Path

from model2hardware.addressing_coverage import audit
from model2hardware.cli import json_text, write_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.input)
    rows = report["fields"]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_output(args.output_dir / "addressing.json", json_text(report))
    write_output(args.output_dir / "fields.csv", buf.getvalue())
    print(json_text(report["summary"]))


if __name__ == "__main__":
    main()
