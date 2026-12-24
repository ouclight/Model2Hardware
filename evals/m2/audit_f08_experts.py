"""Cross-check F08-B against F08-A exports without importing the audit implementation."""

import argparse
import csv
import json
from pathlib import Path


def check(directory: Path, ledger: Path) -> str:
    a = json.loads(ledger.read_bytes())
    b = json.loads((directory / "experts.json").read_bytes())
    for key in (
        "artifact_sha256",
        "history",
        "rate",
        "mode",
        "model_commit",
        "runtime_commit",
        "formula_version",
    ):
        assert b[key] == a[key], key
    assert b["product_updated"] is False and b["scope"] == "F08-B"
    leaves = {op["node_id"]: op for op in a["operators"]}
    target = {key for key in leaves if ".selected_experts." in key and key.endswith("_format")}
    assert len(target) == len(b["pairs"]) == 276
    with (directory / "pairs.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {k: "" if v is None else str(v) for k, v in row.items()} for row in b["pairs"]
        ]
    storage = set()
    for r in b["pairs"]:
        fmt = r["format_node"]
        target.remove(fmt)
        prefix = fmt.removesuffix("_format")
        role = r["role"]
        assert prefix.endswith(f".layer.{r['layer']:03}.ffn.selected_experts.{role}")
        assert r["projection"] == prefix + "_proj" and r["gather"] == prefix + "_gather"
        g, f, p = (leaves[key] for key in (r["gather"], fmt, r["projection"]))
        assert f["inputs"] == [g["output"]] and set(p["inputs"]) == {r["activation"], f["output"]}
        assert f["support"] == r["product_support"] == "unsupported"
        for name in ("compute", "accumulation"):
            assert (
                r["product_" + name] == a["tensors"][p["output"]][name + "_dtype"]["value"] is None
            )
        slots, k, n = a["tensors"][f["output"]]["shape"]["value"]
        assert (slots, k, n) == (r["selected"], r["logical_k"], r["logical_n"])
        down = role == "down"
        assert (r["gemm_m"], r["gemm_n"], r["gemm_k"], r["gemm_topk"]) == (
            (16, 3584, 3072, 1) if down else (1, 6144, 3584, 16)
        )
        assert r["conditional_topk_mul"] == ("BF16" if down else "not_applied")
        assert (
            r["conditional_activation"]
            == r["conditional_decoded_weight"]
            == r["conditional_output_buffer"]
            == "BF16"
        )
        assert r["conditional_accumulation"] == "FP32"
        assert a["tensors"][prefix + "_bank"]["storage_id"] == r["weight_storage"]
        storage.update((r["weight_storage"], r["scale_storage"]))
        assert r["packed_bytes"] == 88080384 and r["scale_bytes"] == 5505024
        assert g["metrics"]["logical_read"]["known_subtotal"] == 93585408
        assert p["metrics"]["macs"]["value"] == r["credited_macs"] == slots * k * n
        assert p["metrics"]["flops"]["value"] == r["credited_flops"] == 2 * slots * k * n
        assert (
            r["conditional_rebias_multiplies"] == r["conditional_scale_multiplies"] == slots * k * n
        )
    assert len(storage) == len(b["banks"]) == 368
    assert sum(x["selected_payload_bytes"] for x in b["banks"]) == 25829572608
    assert b["summary"] == dict(
        pair_count=276,
        bank_parts=368,
        resident_bytes=1446456066048,
        credited_macs=48620371968,
        credited_flops=97240743936,
        packed_bytes=24310185984,
        scale_bytes=1519386624,
        conditional_rebias_multiplies=48620371968,
        conditional_scale_multiplies=48620371968,
    )
    return b["artifact_sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("experts", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    results = {}
    for mode in ("fused", "materialized"):
        for name in ("first", "baseline", "history", "rate"):
            folder = Path(mode) / name
            results[str(folder)] = check(
                args.experts / folder, args.inventory / folder / "coverage.json"
            )
        for file in ("experts.json", "pairs.csv"):
            base = args.experts / mode
            assert (base / "baseline" / file).read_bytes() == (base / "repeat" / file).read_bytes()
    assert len(set(results.values())) == 8
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
