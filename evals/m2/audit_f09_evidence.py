"""Join historical review identities to the final v8 integration and field gaps."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

LINKS = (
    ("MODEL_ANALYSIS", "f01_analysis", "f01_analysis"),
    ("F02_CONVOLUTION", "conv_access", "conv_access"),
    ("F03C_INTEGRATION", "mla_cache", "mla_cache"),
    ("F04_INTEGRATION", "routing_access", "routing_access"),
    ("F05_INTEGRATION", "weight_reads", "weight_reads"),
    ("F06_INTEGRATION", "hybrid_capacity", "hybrid_pool"),
    ("F07_INTEGRATION", "attention_boundaries", "attention_boundaries"),
    ("F08_INTEGRATION", "selection_counts", "f08_topk"),
)
SCENES = {
    "first": 0,
    "baseline": 4096,
    "rate": 4096,
    "history": 8192,
    **{f"s{s}": s for s in range(5758, 5762)},
}


def require(condition, what):
    if not condition:
        raise ValueError(f"F09 evidence mismatch: {what}")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history(outputs):
    result = {}
    for i, (doc, module, test) in enumerate(LINKS, 1):
        key = f"F{i:02d}"
        source = outputs / ("m2" + key.lower())
        spec = Path(f"docs/M2_{doc}_SPEC.md")
        paths = [spec, Path(f"src/model2hardware/{module}.py"), Path(f"tests/test_{test}.py")]
        if i == 1:
            proof = source / "table/verified/chain.json"
            data = read(proof)
            require(
                data["backend_selected"] is None
                and len(data["layers"]) == 92
                and data["summary"]["combined_conditional_argument_calls"] == 187,
                key,
            )
            for index, row in enumerate(data["layers"], 1):
                require(
                    row["layer_index"] == index
                    and row["conditional_delta_dtype"] == "BF16"
                    and row["baseline_delta_dtype"] is None
                    and row["selected"] is False,
                    key,
                )
        else:
            if i == 2:
                base = source / "acceptance"
                proof = base / "report/report.html"
                recorded = read(base / "delivery.json")["html_sha256"]
            else:
                base = source / "integration/acceptance"
                proof = base / ("fused" if i >= 7 else "") / "baseline/report.html"
                data = read(base / "acceptance.json")
                recorded = (
                    data["review_sha256"]
                    if i >= 7
                    else data["cases"]["baseline"]["sha256"]["report.html"]
                )
            require(recorded == digest(proof) and recorded in spec.read_text(), key)
        result[key] = dict(
            evidence=str(proof), sha256=digest(proof), references={str(p): digest(p) for p in paths}
        )
    return result


def gaps(directory, chain):
    by_area = defaultdict(Counter)
    with (directory / "operators.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    mla = {
        r["node_id"].rsplit(".attention.", 1)[0]
        for r in rows
        if r["node_id"].endswith(".attention.cache_read")
    }
    require(len(mla) == 24 and len(rows) == 16195, "layers")
    operators = {row["node_id"]: row for row in rows}
    require(len(operators) == 16195, "duplicate operators")
    phase = "kimi3.decode.baseline.decode"
    # F07 assigns the preceding residual.add to the next AttnRes call.
    for layer in chain:
        index = layer["layer_index"]
        root = f"{phase}.layer.{index:03d}"
        consumer = (
            f"{phase}.layer.{index + 1:03d}.pre_attention"
            if index < 92
            else phase + ".final_attnres"
        )
        merge = operators[root + ".ffn.merge"]
        residual = operators[root + ".residual.add"]
        require(
            layer["node_id"] == root + ".ffn"
            and layer["consumer"] == consumer
            and consumer + ".cast_back" in operators
            and sorted(json.loads(merge["inputs"]))
            == [root + ".ffn.routed_up_proj.out", root + ".ffn.shared.down_proj.out"]
            and merge["output"] in json.loads(residual["inputs"])
            and json.loads(merge["shape"]) == [1, 1, 7168]
            and merge["logical_write_status"] == "incomplete"
            and int(merge["logical_write_subtotal"]) == 7168 * 2
            and merge["storage_dtype"] == merge["stored_shape"] == "",
            root,
        )
    for row in rows:
        key = row["node_id"]
        area = key.split(".")[6 if ".layer." in key else 4]
        if area == "attention":
            area = "MLA" if key.rsplit(".attention.", 1)[0] in mla else "KDA"
        if area in ("pre_ffn", "pre_attention", "final_attnres"):
            area = "AttnRes"
        count = by_area[area]
        count["operators"] += 1
        if row["support"] == "unsupported":
            count["unsupported"] += 1
        for name in ("logical_read", "logical_write", "resident_capacity"):
            status = row[name + "_status"]
            if status != "known":
                count[name + "_" + status] += 1
        if row["rule"] == "F-C-CONTRACT-1":
            count["contractions"] += 1
            for field in ("compute_dtype", "storage_dtype", "accumulation_dtype"):
                if not row[field]:
                    count[field + "_unknown"] += 1
    summary = read(directory / "summary.json")
    total = sum(by_area.values(), Counter())
    for name in ("logical_read", "logical_write", "resident_capacity"):
        for status in ("unknown", "incomplete"):
            require(total[name + "_" + status] == summary["fields"][name].get(status, 0), name)
    for name, value in summary["contraction_unknown"].items():
        require(total[name + "_unknown"] == value, name)
    require(total["unsupported"] == 25 and total["contractions"] == 1738, "totals")
    return dict(by_area=by_area, total=total, conditional_merge_exits=len(chain))


def audit(directory, outputs):
    reports = history(outputs)
    chain = read(Path(reports["F01"]["evidence"]))["layers"]
    cases = {}
    for mode in ("fused", "materialized"):
        base = directory / mode
        for name, s in SCENES.items():
            scenario = read(base / f"scenario-{name}.json")
            conditions = scenario["formats_and_conditions"]
            require(
                conditions["activation_case"]["value"] == "k3_f01_eager_marlin_v1"
                and conditions["operator_count_case"]["value"] == "k3_decode_counts_v1",
                (mode, name, "inherited conditions"),
            )
            row = read(base / f"capacity-{name}.json")
            summary = read(base / "ledger" / name / "summary.json")
            require(
                row["plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8"
                and row["history"] == s
                and row["rate"] == (40 if name == "rate" else 20)
                and row["root_subtotal"] == summary["root_subtotals"]["resident_capacity"]
                and digest(base / name / "kimi3_decode.json") == summary["artifact_sha256"],
                (mode, name),
            )
            facts = {k: v for k, v in row.items() if k not in ("plan", "rate")}
            require(cases.setdefault(s, facts) == facts, (mode, s))
        for filename in ("kimi3_decode.json", "kimi3_decode.nodes.csv"):
            require(
                digest(base / "baseline" / filename) == digest(base / "repeat" / filename), mode
            )
        require(
            digest(base / "roundtrip.json") == digest(base / "baseline/kimi3_decode.json"), mode
        )
    compatibility = directory / "compatibility"
    prior = outputs / "m2f08/integration/decode_counts/verified/compatibility"
    old = ("default", "c5", "v2", "v3", "v4", "v5", "v6", "fused", "materialized")
    for name in old:
        for path in (
            f"scenario-{name}.json",
            f"{name}/kimi3_decode.json",
            f"{name}/kimi3_decode.nodes.csv",
        ):
            require(digest(compatibility / path) == digest(prior / path), path)
    matrix = read(directory / "matrix.json")
    require(
        matrix == dict(artifacts=16, metric_rows=1574704, operators=259120, rate_invariant=True),
        "matrix",
    )
    return dict(
        scope="F09-A",
        semantic_coverage="not_verified",
        completeness="partial",
        evidence=reports,
        capacity_by_history=cases,
        compatibility=old,
        matrix=matrix,
        gaps={m: gaps(directory / m / "ledger/baseline", chain) for m in ("fused", "materialized")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.outputs), indent=2, sort_keys=True))
