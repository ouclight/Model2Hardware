"""Export a developer-only F08-A ledger, flat operator rows and a family summary."""

import argparse
import csv
import io
import json
from pathlib import Path

from model2hardware.cli import json_text, write_output
from model2hardware.operator_coverage import DTYPES, FIELDS, Row, audit


def csv_text(rows: list[Row]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                if isinstance(v, (dict, list))
                else v
                for k, v in row.items()
            }
        )
    return buf.getvalue()


def flatten(row: Row, tensors: dict[str, Row]) -> Row:
    flat = {k: v for k, v in row.items() if k not in {"status", "metrics"}}
    flat["test_scope"] = row["status"]["test_scope"]

    def field(key: str, name: str) -> object:
        item = tensors[key][name]
        return item if name == "storage_id" else item["value"]

    for name in ("shape", "stored_shape", *DTYPES, "storage_id"):
        flat["input_" + name] = [field(k, name) for k in row["inputs"]]
        flat["output_" + name] = field(row["output"], name)
    for name in FIELDS:
        flat[name + "_status"] = row["status"][name]
        for key in ("value", "known_subtotal", "formula_ref"):
            flat[name + "_" + key] = row["metrics"].get(name, {}).get(key)
    return flat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.input)
    output = args.output_dir
    write_output(
        output / "coverage.json",
        json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    write_output(
        output / "operators.csv",
        csv_text([flatten(r, report["tensors"]) for r in report["operators"]]),
    )
    write_output(output / "groups.csv", csv_text(report["groups"]))
    write_output(
        output / "summary.json",
        json_text({k: v for k, v in report.items() if k not in {"operators", "tensors", "groups"}}),
    )
    print(json_text(report["summary"]))


if __name__ == "__main__":
    main()
