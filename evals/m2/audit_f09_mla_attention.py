"""F09-J. Check grouped Triton MLA score tiles, split scratch and latent output."""

import argparse
import csv
import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evals.m2.audit_f09_contractions import FIELDS
from evals.m2.audit_f09_ffn import charge
from evals.m2.audit_f09_merge import HISTORY, PHASE
from evals.m2.audit_f09_mla_bmm import CACHE, LEDGER, PROJECTION, known, verify
from evals.m2.audit_f09_mla_linear import LAYERS
from evals.m2.audit_f09_remaining import OPS
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.contracts import WorkloadIR
from model2hardware.mla_activation import scratch
from model2hardware.runtime_profile import MLABMMProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified

INPUTS = "ddc8fcd0d5b645b93e674f96167f1ea49983762d0bc0e0f53790c49b1cc978dc"
MID_BYTES = 96 * 513 * 4


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-J mismatch: {label}")


def split_example(tokens, maximum, sm_count):
    """Single row, no sliding window, batch invariance off. No device selected."""
    require(
        all(type(v) is int and v > 0 for v in (tokens, maximum, sm_count)) and maximum >= tokens,
        "split parameters",
    )
    ideal = 1 << (max(1, maximum // 512) - 1).bit_length()
    splits = min(ideal, 2 * sm_count)
    span = (tokens + splits - 1) // splits
    active = (tokens + span - 1) // span
    # Full 32-token tiles per split, then a masked tail. Last split may be shorter.
    last = tokens - (active - 1) * span
    tiles = (active - 1) * ((span + 31) // 32) + (last + 31) // 32
    return dict(
        tokens=tokens,
        metadata_max=maximum,
        example_sms=sm_count,
        splits=splits,
        active_splits=active,
        split_span=span,
        last_tokens=last,
        tiles_per_head=tiles,
        mid_requested_B=splits * MID_BYTES,
        mid_written_B=active * MID_BYTES,
        mid_read_B=active * MID_BYTES,
    )


def graph(n):
    query = [1, 1, 96, 576]
    scores = [1, 1, 96, n]
    reduced = [1, 1, 96, 1]
    return {
        "q_concat": ("concat", ("q_absorb", "q_shared"), query),
        "query_format": ("identity", ("q_concat",), query),
        "cache_read": ("paged_kv_read", ("cache_append",), [1, n, 576]),
        "qk": ("batched_matmul", ("query_format", "cache_read"), scores),
        "score_scale": ("scale", ("qk",), scores),
        "valid_positions": ("valid_prefix_mask", ("score_scale",), scores),
        "softmax.max": ("reduce_max", ("valid_positions",), reduced),
        "softmax.shift": ("subtract", ("valid_positions", "softmax.max"), scores),
        "softmax.exp": ("exp", ("softmax.shift",), scores),
        "softmax.sum": ("reduce_sum", ("softmax.exp",), reduced),
        "softmax.divide": ("divide", ("softmax.exp", "softmax.sum"), scores),
        "latent_values": ("slice", ("cache_read",), [1, n, 512]),
        "pv": ("batched_matmul", ("softmax.divide", "latent_values"), [1, 1, 96, 512]),
    }


def check_layer(i, n, ts, stores, aliases, inputs, metrics, nodes):
    p = f"{PHASE}.layer.{i:03d}.attention."
    rules = graph(n)
    for role, (op, args, shape) in rules.items():
        key = p + role
        t = ts[key + ".out"]
        users = {p + r for r, (_, src, _) in rules.items() if role in src}
        if role == "pv":
            users.add(p + "v_expand")
        require(
            nodes[key] == op
            and t["producer"] == key
            and t["shape"]["value"] == shape
            and inputs[key] == {p + a + ".out" for a in args}
            and sorted(t["consumers"]) == sorted(users),
            key,
        )
        if role == "cache_read":
            charge(metrics, key, "logical_read", 1152 * n + 4 * ((n + 5759) // 5760) + 4)
            m = metrics[key, "logical_write"]
            require((m["status"], m["value"], m["unit"]) == ("known", 0, "B"), "KV write")
        else:
            read, write = {"q_concat": (110592, 110592), "qk": (110592, 0), "pv": (0, 98496)}.get(
                role, (0, 0)
            )
            known(metrics, key, read, write, CACHE)
    for name, shape in (("q_absorb", [96, 512]), ("q_shared", [96, 64]), ("v_expand", [96, 128])):
        t = ts[p + name + ".out"]
        require(t["stored_shape"]["value"] == shape and t["storage_dtype"]["value"] == "BF16", name)
    require(inputs[p + "v_expand"] == {p + "pv.out", p + "w_uv.out"}, "latent only")
    known(metrics, p + "v_expand", 12582912 + 98304, 24576, PROJECTION)
    rows = []
    for role, k in (("qk", 576), ("pv", 512)):
        key = p + role
        t = ts[key + ".out"]
        sid = key + ".out.storage"
        require(
            t["storage_id"] == sid
            and aliases[sid] == {key + ".out"}
            and stores[sid]["category"] == "activation"
            and stores[sid]["capacity"]["status"] == "unknown"
            and all(t[f]["value"] is None for f in (*FIELDS, "stored_shape")),
            sid,
        )
        mac = 96 * n * k
        charge(metrics, key, "macs", mac)
        charge(metrics, key, "flops", 2 * mac)
        pv = role == "pv"
        rows.append(
            dict(
                layer=i,
                node=key,
                role=role,
                storage=sid,
                tokens=n,
                macs=mac,
                materialization="latent_output" if pv else "internal_tile",
                conditional_dtype="BF16" if pv else None,
                stored_shape="[1,96,512]" if pv else None,
                standalone_payload_B=98304 if pv else 0,
                separate_lse_B=192 if pv else 0,
                existing_read_B=metrics[key, "logical_read"]["value"],
                existing_write_B=metrics[key, "logical_write"]["value"],
            )
        )
    return rows


def inspect(data, n, trial):
    ir = data["ir"]
    nodes = {n["id"]: n["operator"] for n in ir["nodes"]}
    ts = {t["id"]: t for t in ir["tensors"]}
    stores = {s["id"]: s for s in ir["storages"]}
    aliases = defaultdict(set)
    inputs = defaultdict(set)
    for t in ts.values():
        aliases[t["storage_id"]].add(t["id"])
        for u in t["consumers"]:
            inputs[u].add(t["id"])
    metrics = {(m["node_id"], m["name"]): m["metric"] for m in data["analysis"]["metrics"]}
    keys = {
        k
        for (k, f), m in metrics.items()
        if f == "macs" and (m["formula_ref"] or "").endswith("/F-C-CONTRACT-1")
    }
    require(
        len(keys) == 1738
        and keys == {k for k, op in nodes.items() if op in OPS}
        and [sum(ts[k + ".out"][field]["value"] is None for k in keys) for field in FIELDS]
        == [278, 1324, 1462],
        "v16 precision",
    )

    rows = [
        row
        for i in LAYERS
        for row in check_layer(i, n, ts, stores, aliases, inputs, metrics, nodes)
    ]

    require(
        len(stores) == 17033
        and len(stores.keys() - aliases.keys()) == 327
        and aliases.keys() <= stores.keys(),
        "storage inventory",
    )
    if trial:
        # Only mutate the in-memory baseline. No changes to analysis metrics.
        for row in rows:
            if row["role"] != "pv":
                continue
            stores[row["storage"]]["capacity"] = dict(
                status="known",
                unit="B",
                value=row["standalone_payload_B"],
                known_subtotal=None,
                reason=None,
                formula_ref="F09-J-trial",
                evidence=dict(
                    status="conditional",
                    reference="docs/M2_F09_MLA_ATTENTION_REVIEW.md",
                    explanation="BF16 有效输出，仅供结构核验。",
                    assumptions=["单步未分片 Decode。"],
                ),
            )
            t = ts[row["node"] + ".out"]
            t["stored_shape"] = dict(value=[1, 96, 512], reason=None)
            t["storage_dtype"] = dict(value="BF16", reason=None)
        WorkloadIR.model_validate(ir)
        require(
            sum(ts[k + ".out"]["storage_dtype"]["value"] is None for k in keys) == 254, "trial PV"
        )
    return rows


def scene(args):
    root, mode, name, sha = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_bmm_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, MLABMMProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["formats_and_conditions"]["activation_access_case"]["value"]
        == "k3_single_row_split_mla_direct_marlin_v1"
        and s["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode
        and s["formats_and_conditions"]["mla_linear_case"]["value"] == "k3_split_mla_bf16_v1"
        and s["formats_and_conditions"]["mla_case"]["value"] == "k3_dense_triton_bf16_cold_v1"
        and s["formats_and_conditions"]["decode_context_parallel_size"]["value"] == "1"
        and s["formats_and_conditions"]["mla_attention_backend"]["value"] == "TRITON_MLA"
        and s["formats_and_conditions"]["mla_bmm_case"]["value"] == "k3_cold_mla_bmm_bf16_v1"
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-28-mla-bmm"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data, HISTORY[name] + 1, name == "baseline")


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09j_v16_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    raw = _read_verified(outputs / "m2f09/remaining/final/outputs.csv", LEDGER, 1024**2)
    prior = {
        r["node"]: r
        for r in csv.DictReader(io.StringIO(raw.decode()))
        if r["group"] == "mla_attention"
    }
    refs = verify(Path("sources"), outputs)
    args = [(outputs / "m2f09/v16", *case.split("-"), sha) for case, sha in cases.items()]
    grouped = {}
    require(len(prior) == 48, "prior ledger")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            name = case.split("-")[1]
            require(len(items) == 48 and {r["node"] for r in items} == prior.keys(), case)
            for row in items:
                old = prior[row["node"]]
                require(
                    row["storage"] == old["storage"]
                    and json.loads(old["aliases"]) == [row["node"] + ".out"],
                    case,
                )
            require(grouped.setdefault(name, items) == items, case)
            print(case, "ok", flush=True)
    require(grouped["baseline"] == grouped["rate"], "rate invariance")
    records = [dict(scene=name, **row) for name in HISTORY for row in grouped[name]]
    plans = [dict(scene=name, **split_example(h + 1, h + 1, 8)) for name, h in HISTORY.items()]
    for example in plans:
        previous = scratch(example["tokens"])
        for key, old in (
            ("splits", "splits"),
            ("active_splits", "nonempty_splits"),
            ("mid_read_B", "mid_read_bytes"),
            ("mid_written_B", "mid_write_bytes"),
        ):
            require(example[key] == previous[old], key)
    summary = dict(
        scope="F09-J",
        inputs=cases,
        sources=refs,
        prior_outputs_sha256=LEDGER,
        execution_verified=False,
        product_updated=False,
        internal_qk=24,
        conditional_bf16_pv=24,
        storage_unknown_if_adopted=254,
        compute_unknown=1324,
        accumulation_unknown=1462,
        additional_logical_traffic_B=0,
        global_peak_B=None,
        actual_splits=None,
        split_example_only="M=N, 8 SM, no sliding window, batch invariance off",
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("attention", records), ("split_examples", plans)]:
        with (out / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    audit(args.outputs, args.output_dir, args.jobs)
