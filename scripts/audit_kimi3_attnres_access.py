"""Produce an independent F07-B AttnRes access ledger."""

import argparse
from pathlib import Path

from model2hardware.attnres_access import audit
from model2hardware.cli import json_text, write_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.input, args.sources_root)
    write_output(args.output, json_text(report))
    print(json_text(report["summary"]))


if __name__ == "__main__":
    main()
