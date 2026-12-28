"""Verify F08-C against the standalone A ledger and fixed per-scenario expectations."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

CASES = {
    "first": (0, 20, 1160, 27840),
    "baseline": (4096, 20, 4719752, 113274048),
    "rate": (4096, 40, 4719752, 113274048),
    "history": (8192, 20, 9438348, 226520352),
}


def check(ledger: Path, directory: Path, mode: str, name: str) -> str:
    a = json.loads(ledger.read_bytes())
    c = json.loads((directory / "mla.json").read_bytes())
    history, rate, read, total = CASES[name]
    assert c["scope"] == "F08-C" and c["product_updated"] is False
    assert (c["history"], c["rate"], c["mode"]) == (history, rate, mode)
    for key in (
        "artifact_sha256",
        "history",
        "rate",
        "mode",
        "model_commit",
        "runtime_commit",
        "formula_version",
        "semantic_coverage",
        "completeness",
    ):
        assert a[key] == c[key], key
    with (directory / "nodes.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in c["nodes"]
        ]
    leaves = {r["node_id"]: r for r in a["operators"]}
    expected = {
        k
        for k in leaves
        if k.endswith(
            (".attention.query_format", ".attention.cache_format", ".attention.cache_read")
        )
    }
    assert len(expected) == len(c["nodes"]) == 72
    assert Counter(r["layer"] for r in c["nodes"]) == {i: 3 for i in [*range(3, 92, 4), 92]}
    tokens = history + 1
    pages = len(range(0, tokens, 5760))
    for r in c["nodes"]:
        key = r["node_id"]
        expected.remove(key)
        op = leaves[key]
        kind = r["kind"]
        prefix = key.removesuffix(kind)
        assert prefix.endswith(f".layer.{r['layer']:03d}.attention.")
        source = {
            "query_format": "q_concat",
            "cache_format": "kv_concat",
            "cache_read": "cache_append",
        }[kind]
        assert [r["input"]] == op["inputs"] == [prefix + source + ".out"]
        assert r["output"] == op["output"] == key + ".out"
        assert op["support"] == r["product_support"] == "unsupported"
        assert r["product_special_status"] == op["status"]["special_operations"] == "unknown"
        assert r["conditional_dtype"] == "BF16"
        for item in ("macs", "flops"):
            assert r["product_" + item] == op["metrics"][item]["value"] is None
            assert r["conditional_conversion_" + item] == 0
        assert r["product_write_bytes"] == op["metrics"]["logical_write"]["value"] == 0
        assert r["product_read_status"] == op["status"]["logical_read"]
        assert r["product_read_bytes"] == op["metrics"]["logical_read"]["value"]
        out = a["tensors"][op["output"]]
        assert out["storage_dtype"]["value"] == r["product_storage_dtype"]
        if kind != "query_format":
            assert a["tensors"][prefix + "latent_kv.before"]["storage_id"] == r["cache_storage"]
            assert a["tensors"][prefix + "latent_kv_write.out"]["storage_id"] == r["cache_storage"]
        if kind == "cache_read":
            assert r["product_read_status"] == "incomplete" and r["product_read_bytes"] is None
            assert r["address_integer_operations"] is None
            assert (r["tokens"], r["pages"]) == (tokens, pages)
            assert out["shape"]["value"] == [1, tokens, 576]
            assert r["kv_bytes"] == tokens * (512 + 64) * 2
            assert r["length_bytes"] == 4 and r["page_id_bytes"] == 4 * pages
            assert (
                r["credited_read_bytes"] == op["metrics"]["logical_read"]["known_subtotal"] == read
            )
            assert all(
                op["output"] in leaves[prefix + user]["inputs"] for user in ("qk", "latent_values")
            )
        else:
            assert r["product_read_status"] == "known" and r["product_read_bytes"] == 0
            assert out["shape"]["value"] == a["tensors"][r["input"]]["shape"]["value"]
            assert r["credited_read_bytes"] is None
    assert c["summary"] == dict(
        format_count=48,
        cache_read_count=24,
        kv_bytes=24 * tokens * 1152,
        page_id_bytes=96 * pages,
        length_bytes=96,
        credited_read_bytes=total,
    )
    return c["artifact_sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("mla", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    results = {}
    for mode in ("fused", "materialized"):
        for name in CASES:
            folder = Path(mode) / name
            results[str(folder)] = check(
                args.inventory / folder / "coverage.json", args.mla / folder, mode, name
            )
        for file in ("mla.json", "nodes.csv"):
            base = args.mla / mode
            assert (base / "baseline" / file).read_bytes() == (base / "repeat" / file).read_bytes()
    assert len(set(results.values())) == 8
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
