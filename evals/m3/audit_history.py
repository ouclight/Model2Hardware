"""Independently compare D09 HTML, JSON and the F09 per-node CSV receipts."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from audit_modules import read_learning


def audit(root: Path, folder: Path) -> dict:
    mode = folder.name
    sha, home, _ = read_learning(folder)
    raw = (folder.parent / f"history-{mode}.json").read_bytes()
    assert home["history_json"].encode() == raw
    data = json.loads(raw)
    pins = json.loads(
        (Path(__file__).resolve().parents[1] / "m2/f09n_v20_inputs.json").read_bytes()
    )
    order = ["first", "baseline", "s5758", "s5759", "s5760", "s5761", "history"]
    assert [p["history"] for p in data["points"]] == [0, 4096, 5758, 5759, 5760, 5761, 8192]
    prefix = "kimi3.decode.baseline.decode.layer."
    checks = 0
    for scene, p in zip(order, data["points"], strict=True):
        receipt = json.loads((root / "audit" / f"{mode}-{scene}.json").read_bytes())
        assert p["sha256"] == receipt["sha256"] == pins[f"{mode}-{scene}"]
        path = root / mode / scene / "kimi3_decode.nodes.csv"
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["csv_sha256"]
        expected = {}
        for name, index in (("KDA", "001"), ("MLA", "003")):
            node = prefix + index + ".attention"
            assert data["nodes"][name] == node
            for metric in ("flops", "logical_read", "logical_write"):
                expected[node, metric] = p[name][metric]
        for name, leaf in (
            ("conv", "001.attention.conv_history"),
            ("recurrent", "001.attention.recurrent"),
            ("kv", "003.attention.latent_kv"),
        ):
            assert data["states"][name] == prefix + leaf + ".storage"
            expected[prefix + leaf + "_write", "resident_capacity"] = p["state"][name]
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row["node_id"], row["metric"]) not in expected:
                    continue
                m = expected.pop((row["node_id"], row["metric"]))
                assert (
                    int(row["history_tokens"]) == p["history"]
                    and float(row["target_tokens_per_second"]) == 20
                )
                assert row["analysis_plan"] == data["plan"]
                assert (row["status"], row["unit"]) == (m["status"], m["unit"])
                for field in ("value", "known_subtotal"):
                    assert (int(row[field]) if row[field] else None) == m[field]
                if row["metric"] != "resident_capacity":
                    assert (row["reason"] or None) == m["reason"]
                checks += 1
                if not expected:
                    break
        assert not expected
    assert checks == 63
    return {
        "html_sha256": sha,
        "comparison_sha256": hashlib.sha256(raw).hexdigest(),
        "csv_records": checks,
        "samples": len(order),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
