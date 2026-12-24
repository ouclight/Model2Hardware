"""Cross-check F06-A JSON and CSV against the frozen Decode cases, without product code."""

import argparse
import csv
import json
from pathlib import Path


def require(ok, context):
    if not ok:
        raise ValueError(f"F06-A mismatch: {context}")


def check_case(directory, history, rate):
    data = json.loads((directory / "state.json").read_bytes())
    require(
        data["scope"] == "F06-A"
        and (data["history_tokens"], data["target_tokens_per_second"]) == (history, rate),
        directory,
    )
    n = history + 1
    # Fixed zero-based MLA layers are every fourth through 91 plus the last layer.
    mla = {*range(3, 92, 4), 92}
    sizes = {"conv_history": 221184, "recurrent": 6291456, "latent_kv": 1152 * n}
    expected = {}
    for i in range(93):
        for name in ("latent_kv",) if i in mla else ("conv_history", "recurrent"):
            sid = f"kimi3.decode.baseline.decode.layer.{i:03d}.attention.{name}.storage"
            expected[sid] = dict(
                layer=i,
                state=name,
                storage_id=sid,
                dtype="FP32" if name == "recurrent" else "BF16",
                active_bytes=sizes[name],
                allocated_bytes=None,
            )
    with (directory / "states.csv").open(encoding="utf-8", newline="") as stream:
        for row, record in zip(csv.DictReader(stream), data["states"], strict=True):
            sid = record["storage_id"]
            require(expected.pop(sid, None) == record, sid)
            require(row == {k: "" if v is None else str(v) for k, v in record.items()}, sid)
    require(not expected, directory)
    summary = data["summary"]
    active = 449372160 + 27648 * n
    require(
        summary["active_by_state"]
        == dict(conv_history=15261696, recurrent=434110464, latent_kv=27648 * n)
        and summary["active_bytes"] == active
        and summary["resident_subtotal_bytes"] == 1559965580416 + active,
        directory,
    )
    for key in (
        "allocated_pool_bytes",
        "null_block_bytes",
        "state_copy_bytes",
        "metadata_access_bytes",
    ):
        require(summary[key] is None, key)
    for p, item in zip((16, 32, 64, 96, 128), data["mla_page_cases"], strict=True):
        empty = (-n) % p
        require(
            item
            == dict(
                selected=False,
                tokens_per_page=p,
                pages_per_layer=1 + history // p,
                tail_tokens_per_layer=empty,
                mla_tail_bytes=empty * 27648,
                mla_whole_pages_bytes=(n + empty) * 27648,
            ),
            p,
        )
    return data


def audit(root):
    reports = {
        case: check_case(root / case, h, r)
        for case, h, r in (
            ("first", 0, 20),
            ("baseline", 4096, 20),
            ("rate", 4096, 40),
            ("history", 8192, 20),
        )
    }
    for name in ("states.csv", "state.json"):
        require(
            (root / "baseline" / name).read_bytes() == (root / "repeat" / name).read_bytes(), name
        )
    reports["rate"]["target_tokens_per_second"] = 20
    require(reports["rate"] == reports["baseline"], "rate invariance")
    return {key: report["summary"]["active_bytes"] for key, report in reports.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), sort_keys=True))
