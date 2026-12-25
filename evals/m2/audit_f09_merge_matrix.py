"""Check F09-C against independent F07 MoE and AttnRes ledgers."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

# F07-C MoE and F07-B AttnRes report digests, in that order.
LEDGERS = {
    "first": [
        "e6cb23983872aa5a4e0e2b7530452834e08e69837481c64a859300718cd05ce6",
        "a75382b37974ff13789ee1c4b496b5c89b44afc0477bd0eb5aff99bbdf6826d6",
    ],
    "baseline": [
        "8cf604a565a32b834470799aac145eaf427261b28f6e3d5a38c21b1f7a4b1278",
        "a2ccd633359b70beb37eded3e300a4d30aea6acab3a915379e37d7044fee7ab9",
    ],
    "history": [
        "8ff23d763395d9eb877a225b011d928da13a27775b2de970780bf78608690f72",
        "2bcd2dcfad83b7ae24f0c27a577eda8d8c5e74a062a00bed6d6ed23e0ea4ceb6",
    ],
    "rate": [
        "f71c5a6c5c89bc5b285b42899f36338338d0292cf923501f6015d388e7c3ce8b",
        "fc3354953e97e9815d0a187189cf2e7354532ed40e26ec6178cf7f53e98e22a0",
    ],
}


def check(ok, label):
    if not ok:
        raise ValueError(f"F09-C ledger mismatch: {label}")


def compare(report, csv_rows, f07):
    rows = report["layers"]
    check(
        report["scope"] == "F09-C"
        and report["global_peak_B"] is None
        and report["additional_traffic_B"] == 0
        and report["product_updated"] is False
        and report["execution_verified"] is False,
        "scope",
    )
    check(len(rows) == 92 and len({row["storage"] for row in rows}) == 92, "storages")
    check(
        csv_rows == [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows],
        "CSV",
    )
    for case, hashes in LEDGERS.items():
        raw = [(f07 / kind / "final" / f"{case}.json").read_bytes() for kind in ("moe", "attnres")]
        check([hashlib.sha256(data).hexdigest() for data in raw] == hashes, (case, "digest"))
        moe, attn = map(json.loads, raw)
        check(
            moe["artifact_sha256"] == attn["artifact_sha256"]
            and moe["model_commit"] == attn["model_commit"] == report["sources"]["model"]
            and moe["runtime_commit"] == attn["runtime_commit"] == report["sources"]["vllm"]
            and len(moe["cases"]) == 2
            and len(attn["calls"]) == 187,
            case,
        )
        for branch in moe["cases"]:
            check(
                branch["merge_live_payload_bytes"] == 43008
                and branch["operations"][-1]
                == dict(
                    inputs=["projected", "shared_output"],
                    operation="merge",
                    output="merged",
                    owner="merge",
                    read_bytes=28672,
                    write_bytes=14336,
                ),
                case,
            )
        for i, (layer, row) in enumerate(zip(moe["layers"], rows, strict=True), 1):
            call = attn["calls"][2 * i + 2]
            check(
                row["layer"] == i
                and layer["output"] == call["delta_source"] == row["node"]
                and layer["next_attnres"] == call["module"]
                and call["activation_owner"] == row["delta_owner"]
                and call["inplace_update"] == row["residual"]
                and row["tensor"] == row["node"] + ".out"
                and row["storage"] == row["tensor"] + ".storage",
                (case, i, "mapping"),
            )
            check(
                row["conditional_storage_dtype"] == "BF16"
                and row["conditional_stored_shape"] == [1, 7168]
                and row["logical_shape"] == [1, 1, 7168]
                and row["compute_dtype"] is row["accumulation_dtype"] is None
                and row["simultaneous_three_rows_B"] == 43008
                and row["existing_read_B"] == 28672
                and call["delta_read"]
                == row["delta_in_owner_B"]
                == row["conditional_payload_B"]
                == row["existing_write_B"]
                == 14336
                and sum(call[k + "_read"] for k in ("prefix", "delta", "block"))
                == row["owner_read_B"]
                and sum(call[k + "_write"] for k in ("output", "prefix", "block"))
                == row["owner_write_B"],
                (case, i, "bytes"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--f07", type=Path, default=Path("outputs/m2f07"))
    args = parser.parse_args()
    with (args.report / "layers.csv").open(newline="") as stream:
        compare(
            json.loads((args.report / "merge.json").read_bytes()),
            list(csv.DictReader(stream)),
            args.f07,
        )
    print("F09-C JSON/CSV + F07: 4 x 92 pairs OK")
