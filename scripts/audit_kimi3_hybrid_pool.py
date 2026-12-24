"""Audit the conditional K3 hybrid pool without changing the v5 report."""

import argparse
import csv
import io
import json
from pathlib import Path

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.hybrid_pool import audit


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
    case = report["case"]
    rows = case["groups"]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf, fieldnames=["selected", "manager_block_tokens", *rows[0]], lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                **row,
                "selected": "false",
                "manager_block_tokens": case["manager_block_tokens"],
                "layers": json.dumps(row["layers"], separators=(",", ":")),
            }
        )
    write_output(args.output, json_text(report))
    write_output(args.csv, buf.getvalue())
    print(json_text({k: v for k, v in case.items() if k != "groups"}))


if __name__ == "__main__":
    main()
