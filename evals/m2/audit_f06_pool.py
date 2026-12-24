"""Independent F06-B reconciliation against verified F06-A rows. Standard library only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from audit_f06_active import check_case, require

RECEIPT = "b97bc74c2e2f0614e1897c452dc5e65f95adb9719abf8432d2acaf24570633c7"


def compare(directory, active, receipt):
    report = json.loads((directory / "pool.json").read_bytes())
    require(report["scope"] == "F06-B" and report["sources"] == receipt, directory)
    for field in (
        "model_commit",
        "runtime_commit",
        "profile_sha256",
        "snapshot_files",
        "history_tokens",
        "target_tokens_per_second",
    ):
        require(report[field] == active[field], field)
    for field in ("metadata_access_bytes", "state_copy_bytes"):
        require(report[field] is None, field)
    case = report["case"]
    require(
        case["selected"] is False
        and case["initial_block_token_cases"] == list(range(16, 129, 16))
        and case["state_alignment_byte_cases"] == [1, 16],
        "scope",
    )
    for field in (
        "pool_blocks",
        "allocated_pool_bytes",
        "pool_budget_bytes",
        "free_blocks",
        "deployment_max_tokens",
        "kernel_block_tokens",
    ):
        require(case[field] is None, field)
    # Derive page geometry from the active audit, independently of product helpers.
    n = active["history_tokens"] + 1
    states = active["summary"]["active_by_state"]
    kda = (states["conv_history"] + states["recurrent"]) // 69
    entry = states["latent_kv"] // (24 * n)
    page = case["layer_page_bytes"]
    require(
        page == 5760 * entry
        and case["manager_block_tokens"] == 5760
        and page - 128 * entry < kda <= page,
        "alignment",
    )
    block = 24 * page
    require(
        case["block_bytes"] == block
        and case["null_block_bytes"] == block
        and case["null_block_id"] == 0,
        "shared null",
    )
    partition = [list(range(i, 92, 4)) for i in range(4)]
    partition[-1].append(92)
    with (directory / "groups.csv").open(encoding="utf-8", newline="") as stream:
        for i, (ids, row, group) in enumerate(
            zip(partition, csv.DictReader(stream), case["groups"], strict=True)
        ):
            used = sum(r["active_bytes"] for r in active["states"] if r["layer"] in ids)
            blocks = 1 if i < 3 else 1 + (n - 1) // 5760
            expected = dict(
                case_group=i,
                kind="KDA" if i < 3 else "MLA",
                layers=ids,
                active_bytes=used,
                request_blocks=blocks,
                request_block_bytes=blocks * block,
                unused_layer_bytes=page if i < 3 else 0,
                kda_padding_bytes=23 * (page - kda) if i < 3 else 0,
                mla_tail_bytes=0 if i < 3 else 24 * entry * ((-n) % 5760),
            )
            require(group == expected, (directory, i))
            csv_fields = {k: str(v) for k, v in expected.items()}
            csv_fields.update(
                layers=json.dumps(ids, separators=(",", ":")),
                selected="false",
                manager_block_tokens="5760",
            )
            require(row == csv_fields, (directory, i, "CSV"))
    for field in (
        "active_bytes",
        "kda_padding_bytes",
        "mla_tail_bytes",
        "unused_layer_bytes",
        "request_blocks",
        "request_block_bytes",
    ):
        require(case[field] == sum(g[field] for g in case["groups"]), field)
    require(case["active_bytes"] == active["summary"]["active_bytes"], "active")
    require(
        case["request_and_null_bytes"]
        == block + case["request_block_bytes"]
        == block * (5 + (n - 1) // 5760),
        "reservation",
    )
    return case


def audit(root, active):
    raw = Path("evals/m2/hybrid_pool_sources.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RECEIPT, "source receipt")
    reports = {}
    for name, h, r in (
        ("first", 0, 20),
        ("baseline", 4096, 20),
        ("rate", 4096, 40),
        ("history", 8192, 20),
    ):
        reports[name] = compare(root / name, check_case(active / name, h, r), json.loads(raw))
    require(reports["baseline"] == reports["rate"], "rate invariance")
    for name in ("pool.json", "groups.csv"):
        require(
            (root / "baseline" / name).read_bytes() == (root / "repeat" / name).read_bytes(), name
        )
    return {name: case["request_block_bytes"] for name, case in reports.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--active", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.active), sort_keys=True))
