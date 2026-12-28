"""F08-E. Link verified v7 leaves to small count fixtures and conditional Top-K evidence."""

import argparse
import ast
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_f08_coverage import CASES, require, verify

from model2hardware.cli import MAX_INPUT_BYTES, json_text, write_output
from model2hardware.linear_path_sources import routing_kernel_sources
from model2hardware.operator_coverage import REFERENCES, VERSION
from model2hardware.routing_conditions import routing_case
from model2hardware.selection_counts import selection_counts
from model2hardware.snapshots import load_kimi3_sources
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

FIXTURE = Path("evals/m2/f08_counts.csv")
RELATED = {
    "kimi3_expansion": (
        "situ_emitted_graph_matches_direct_scalar_formula",
        "normalization_emitted_graph_matches_direct_formula",
        "stable_softmax_emitted_graph",
        "attnres_uses_raw_values_and_scores_all_sources",
        "kda_recurrence_emitted_graph_matches_direct_matrix_equation",
        "router_emitted_graph_gathers_uncorrected_scores",
        "mla_latent_path_matches_independent_expanded_attention",
        "dynamic_expert_batch_matches_independent_selected_mlp_loop",
        "kda_convolution_uses_raw_history_and_shifts_before_activation",
    ),
    "routing_semantics": (
        "real_width_cutoff_tie",
        "nonfinite_and_padding",
        "four_worker_merge_at_real_width",
    ),
    "f08_counts": ("operator_golden", "two_stage_selection"),
}


def test_index():
    links = []
    for module, names in RELATED.items():
        path = Path(f"tests/test_{module}.py")
        available = {
            n.name for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
        }
        for name in names:
            require("test_" + name in available, name)
            links.append(f"{path}::test_{name}")
    return links


def mapping(ledger):
    with FIXTURE.open() as stream:
        fixtures = list(csv.DictReader(stream, delimiter="|"))
    cases = defaultdict(list)
    for f in fixtures:
        rule = "F-C-" + f["rule"] + ("" if f["rule"] == "UNKNOWN" else "-1")
        cases[f["operator"], rule].append(f)
    require(
        len(cases) == 45 and len({f["id"] for f in fixtures}) == len(fixtures) == 50,
        "fixture coverage",
    )
    tensors = ledger["tensors"]
    links = []
    for r in ledger["operators"]:
        key = r["node_id"]
        op = r["operator"]
        matches = cases[op, r["rule"]]
        if r["rule"] == "F-C-CONTRACT-1":
            matches = [f for f in matches if f["axes"] == r["formula"].split(";")[0]]
        elif op == "reduce_sum":
            matches = [f for f in matches if r["formula"].startswith("axes=(" + f["axes"] + ",)")]
        elif op == "multiply":
            matches = [f for f in matches if len(f["inputs"].split()) == len(r["inputs"])]
        elif op == "reduce_max":
            singleton = tensors[r["inputs"][0]]["shape"]["value"][-1] == 1
            matches = [f for f in matches if (f["id"] == "first") == singleton]
        require(len(matches) == 1, key)
        fixture = matches[0]["id"]
        scope = "operator_example"
        if r["support"] == "unsupported":
            scope = "unknown_guard"
        elif op == "topk_indices":
            scope = "conditional_selection"
        links.append(
            dict(
                node_id=key,
                operator=op,
                rule=r["rule"],
                fixture=fixture,
                scope=scope,
                test=f"tests/test_f08_counts.py::test_operator_golden[{fixture}]",
            )
        )
    require(len({r["node_id"] for r in links}) == len(links) == 16195, "leaf coverage")
    require({(r["operator"], r["rule"]) for r in links} == set(cases), "rule coverage")
    return links


def selection(ledger, indices):
    ops = {r["node_id"]: r for r in ledger["operators"] if r["operator"] == "topk_indices"}
    tensors = ledger["tensors"]
    rows = []
    for i in indices:
        p = f"kimi3.decode.baseline.decode.layer.{i:03d}.ffn.router."
        r = ops.pop(p + "topk")
        require(r["inputs"] == [p + "corrected.out"] and r["output"] == p + "topk.out", p)
        scores = tensors[r["inputs"][0]]
        ids = tensors[r["output"]]
        require(scores["shape"]["value"] == [1, 1, 896] and ids["shape"]["value"] == [1, 1, 16], p)
        require(ids["storage_dtype"]["value"] == "INT32", p)
        m = r["metrics"]
        require(
            r["status"]["special_operations"] == "unknown"
            and m["special_operations"]["value"] is None,
            p,
        )
        require(
            m["logical_write"]["value"] == 64 and m["macs"]["value"] == m["flops"]["value"] == 0, p
        )
        rows.append(
            dict(
                node_id=r["node_id"],
                product_special_operations=None,
                **selection_counts(scores["shape"]["value"][-1], ids["shape"]["value"][-1]),
            )
        )
    require(not ops and len(rows) == 92, "routing rows")
    return rows


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def run(source, directory, output, mode, name):
    raw = source / "kimi3_decode.json"
    require(raw.stat().st_size <= MAX_INPUT_BYTES, "input size")
    with raw.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    require(REFERENCES.get(sha) == (mode, *CASES[name]), "pinned v7 input")
    checked = verify(source, directory, mode, name)
    ledger = json.loads((directory / "coverage.json").read_bytes())
    require(
        ledger["artifact_sha256"] == checked["artifact_sha256"] == sha
        and ledger["scope"] == "F08-A"
        and ledger["model_commit"] == MODEL_COMMIT
        and ledger["runtime_commit"] == RUNTIME_COMMIT
        and ledger["formula_version"] == VERSION,
        "ledger identity",
    )
    config = routing_case(load_kimi3_sources(Path("sources")).text_config)
    receipt = routing_kernel_sources()
    links = mapping(ledger)
    rows = selection(ledger, config["layer_indices"])
    summary = dict(
        scope="F08-E",
        product_updated=False,
        verified=checked,
        fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        related_tests=test_index(),
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        routing_receipt=receipt,
        formula_version=VERSION,
        fixture_hits=Counter(r["fixture"] for r in links),
        coverage=Counter(r["scope"] for r in links),
        evidence="docs/M2_F08_OPERATOR_COVERAGE_SPEC.md#8-f08-e",
        conditions=[
            "v7 CUDA fused single group 896/16, four worker warps and one merge",
            "packed score/index key, padding included, 32-way max as 31 binary comparisons",
            "exclude equality, control and hardware operations from ordering",
        ],
        conditional_order_comparisons=sum(r["conditional_order_comparisons"] for r in rows),
        product_topk_special_operations=None,
    )
    write_output(output / "fixtures.csv", csv_text(links))
    write_output(output / "selection.csv", csv_text(rows))
    write_output(output / "counts.json", json_text(summary))
    print(json_text(summary["coverage"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("mode", choices=("fused", "materialized"))
    cli.add_argument("case", choices=CASES)
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    run(args.source, args.inventory, args.output_dir, args.mode, args.case)
