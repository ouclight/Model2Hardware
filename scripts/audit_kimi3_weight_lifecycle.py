"""Offline F05-C audit for the fixed Kimi3 v4 Decode artifact."""

import argparse
import csv
import io
import json
from pathlib import Path

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.weight_lifecycle import audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    report = audit(load_artifact(args.input), args.sources_root)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(report["parameters"][0]), lineterminator="\n")
    writer.writeheader()
    for row in report["parameters"]:
        writer.writerow(
            {
                k: json.dumps(v, separators=(",", ":")) if isinstance(v, dict) else v
                for k, v in row.items()
            }
        )
    write_output(args.output, json_text(report))
    write_output(args.csv, buf.getvalue())
    print(json_text({k: v for k, v in report["summary"].items() if not isinstance(v, dict)}))


if __name__ == "__main__":
    main()
