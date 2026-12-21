"""Independent F02-C acceptance checks on trusted local exports. No execution of vLLM."""

import argparse
import csv
import hashlib
from pathlib import Path

from model2hardware.cli import json_text, load_artifact
from model2hardware.exports import nodes_csv
from model2hardware.snapshots import load_kimi3_sources

ROOT = "kimi3.decode.baseline"
PHASE = ROOT + ".decode"
READ, WRITE = "logical_read", "logical_write"
SPEC = "docs/M2_F02_CONVOLUTION_SPEC.md#3-区域与唯一归属"


def require(condition, context):
    if not condition:
        raise ValueError(f"F02-C mismatch: {context}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path, scenario):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["node_id"], row["metric"]
            require(key not in rows, key)
            require(
                (int(row["history_tokens"]), float(row["target_tokens_per_second"])) == scenario,
                key,
            )
            rows[key] = tuple(row[k] for k in ("status", "value", "known_subtotal", "unit"))
    require(len(rows) == 98563, "CSV size")
    return rows


def amount(rows, node, name):
    status, value, subtotal, unit = rows[node, name]
    require(unit == "B" and status in {"incomplete", "known"}, (node, name))
    return int(value if status == "known" else subtotal)


def check_region(artifact, rows, kda, old):
    # Frozen oracle from section 4. Do not import member or cost rules from the product.
    leaves = {n.id for n in artifact.ir.nodes if n.kind == "operator"}
    charged = {
        (m.node_id, m.name) for m in artifact.analysis.metrics if m.metric.formula_ref == SPEC
    }
    actual = set()
    for i in range(93):
        layer = PHASE + f".layer.{i:03d}"
        a = layer + ".attention"
        c, r = a + ".convolution", a + ".recurrence"
        if i not in kda:
            require(not any(key.startswith((c + ".", r + ".")) for key in leaves), layer)
            for name in (READ, WRITE):
                require(rows[layer, name] == old[layer, name], layer)
            continue
        conv = {key for key in leaves if key.startswith(c + ".")} | {a + ".conv_history_write"}
        rec = {key for key in leaves if key.startswith(r + ".")} | {a + ".recurrent_write"}
        require(len(conv) == 12 and len(rec) == 33 and conv.isdisjoint(rec), a)
        require((conv | rec) <= leaves and actual.isdisjoint(conv | rec), a)
        actual.update(conv | rec)
        reads = {
            c + ".qkv_stack": 73728,
            c + ".window": 221188,
            c + ".product": 589824,
            r + ".state_float": 6291460,
            r + ".a_exp": 384,
            r + ".gate_bias": 49152,
            **{r + "." + owner: 24576 for owner in ("q_l2.cast", "k_l2.cast", "error")},
        }
        writes = {
            a + ".conv_history_write": 221184,
            a + ".recurrent_write": 6291456,
            **{c + "." + channel: 24576 for channel in "qkv"},
        }
        missing = {(r + ".gate_bias", READ), (r + ".beta_sigmoid", READ), (r + ".cast_back", WRITE)}
        for key in conv | rec:
            for name, values in ((READ, reads), (WRITE, writes)):
                n = str(values.get(key, 0))
                expected = (
                    ("incomplete", "", n, "B") if (key, name) in missing else ("known", n, "", "B")
                )
                require(rows[key, name] == expected, (key, name))
        for name, total, subtree, increment, rec_inc in (
            (READ, 884740, 884740, 368648, 73732),
            (WRITE, 294912, 73728, 294912, 0),
        ):
            require(sum(amount(rows, key, name) for key in conv) == total, (c, name))
            require(rows[c, name] == ("known", str(subtree), "", "B"), (c, name))
            for key, delta in ((r, rec_inc), (a, increment), (layer, increment)):
                require(amount(rows, key, name) - amount(old, key, name) == delta, (key, name))
        require(amount(old, c + ".product", READ) == 589824, c)
    expected_charges = {(key, name) for key in actual for name in (READ, WRITE)}
    require(charged == expected_charges, "F02 member and metric coverage")
    for key in (PHASE, ROOT):
        for name, delta in ((READ, 25436712), (WRITE, 20348928)):
            require(amount(rows, key, name) - amount(old, key, name) == delta, (key, name))
    return len(actual)


def audit(directory, prior, sources):
    config = load_kimi3_sources(sources).text_config["linear_attn_config"]
    kda = {n - 1 for n in config["kda_layers"]}
    mla = {n - 1 for n in config["full_attn_layers"]}
    require(len(kda) == 69 and len(mla) == 24 and kda | mla == set(range(93)), "layer map")
    old = table(prior / "kimi3_decode.nodes.csv", (4096, 20))
    report = directory / "report"
    for filename in ("analysis.json", "nodes.csv", "report.html", "export_manifest.json"):
        require(digest(report / filename) == digest(directory / "repeat" / filename), filename)
    results = {}
    for label, scenario in (
        ("baseline", (4096, 20)),
        ("rate", (4096, 40)),
        ("history", (8192, 20)),
    ):
        src = directory / label / "kimi3_decode.json"
        csv_path = directory / label / "kimi3_decode.nodes.csv"
        artifact = load_artifact(src)
        require(
            artifact.analysis.formula_version == "m2-resource-3-kda-conv"
            and artifact.analysis.completeness == "partial"
            and not artifact.runtime_bindings
            and artifact.semantic_coverage == "not_verified",
            label,
        )
        require(json_text(artifact.model_dump(mode="json")).encode() == src.read_bytes(), src)
        require(nodes_csv(artifact).encode() == csv_path.read_bytes(), csv_path)
        rows = table(csv_path, scenario)
        require(rows.keys() == old.keys(), label)
        if label == "baseline":
            require(
                digest(src) == digest(report / "analysis.json")
                and digest(csv_path) == digest(report / "nodes.csv"),
                "repeat build",
            )
            require(
                all(rows[k] == old[k] for k in rows if k[1] not in (READ, WRITE)), "other metrics"
            )
            for name, n in (
                (READ, 503663016),
                (WRITE, 454459392),
                ("resident_capacity", 493817728),
            ):
                require(rows[ROOT, name] == ("incomplete", "", str(n), "B"), name)
        members = check_region(artifact, rows, kda, old)
        results[label] = {
            "history": scenario[0],
            "rate": scenario[1],
            "members": members,
            "json_sha256": digest(src),
            "csv_sha256": digest(csv_path),
        }
        del artifact, rows
    return {
        "scenarios": results,
        "html_sha256": digest(report / "report.html"),
        "visual_acceptance": "requires_human_review",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--c5", type=Path, default=Path("outputs/m2c5/fused_access"))
    parser.add_argument("--sources", type=Path, default=Path("sources"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json_text(audit(args.directory, args.c5, args.sources))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(result)
    print(result, end="")
