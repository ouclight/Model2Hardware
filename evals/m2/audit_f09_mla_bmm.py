"""F09-I. Check the two cold MLA BMM outputs against v15 and pinned CUDA sources."""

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
from evals.m2.audit_f09_mla_linear import LAYERS
from evals.m2.audit_f09_mla_linear import verify as verify_linear
from evals.m2.audit_f09_remaining import OPS
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.contracts import WorkloadIR
from model2hardware.mla_projection import check_views, cold_views
from model2hardware.runtime_profile import MLALinearProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified, load_kimi3_sources

INPUTS = "154204fa23691f8c321d2521a4c7c9a601a366718a71639c86e0500f5cd924d5"
LEDGER = "785c3fe632ff24560e0a56fddc76195c31b48ec6802f3be67ef1e8a70303fa46"
PROJECTION = "docs/M2_F03C_INTEGRATION_SPEC.md#4-c3-吸收投影"
CACHE = "docs/M2_F03C_INTEGRATION_SPEC.md#3-c2-缓存与调用边界"
# Left operand, right operand, consumer, K, N, per-head input stride in elements.
BMM = {
    "q_absorb": ("q_nope", "w_uk", "q_concat", 128, 512, 192),
    "v_expand": ("pv", "w_uv", "flatten", 512, 128, 512),
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-I mismatch: {label}")


def verify(root, outputs):
    refs = verify_linear(root, outputs)
    cp = load_kimi3_sources(root).checkpoint
    hashes = {}
    for i in LAYERS:
        key = f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight"
        w = cp.entries[key]
        require(
            w.name == key
            and w.shape == (24576, 512)
            and w.dtype == "BF16"
            and w.nbytes == 25165824,
            key,
        )
        hashes[key] = cp.files[w.header].sha256
    refs["kv_b_headers"] = hashes
    return refs


def operand(strides, m, n):
    """ATen prepare_batch_matrix_for_cublas with transpose_result=True, real BF16."""
    batch, leading, fast = strides
    require(
        all(type(v) is int and v > 0 for v in (batch, leading, fast, m, n)),
        "invalid BMM stride or extent",
    )
    if fast == 1 and leading >= max(1, m):
        return "N", leading
    if leading == 1 and fast >= max(1, n):
        return "T", fast
    raise ValueError("unverified clone or layout")


def layouts():
    uk, uv = cold_views(96, 512, 128, 128)
    check_views(uk, uv)
    rows = []
    for role, view in (("q_absorb", uk), ("v_expand", uv)):
        _, _, _, k, n, step = BMM[role]
        # Row-major result transposes the product for the BLAS call, swapping A and B.
        # Q is sliced from [1,96,192]. V has a transposed preallocated out= target.
        x = (step, 96 * step, 1)
        out = (n, n if role == "q_absorb" else 96 * n, 1)
        a, lda = operand(view.stride, n, k)
        b, ldb = operand(x, k, 1)
        require(out[2] == 1 and out[1] >= n and view.shape == (96, k, n), role)
        rows.append(
            dict(
                role=role,
                batches=96,
                m=n,
                n=1,
                k=k,
                transa=a,
                transb=b,
                lda=lda,
                ldb=ldb,
                ldc=out[1],
                stride_a=view.stride[0],
                stride_b=x[0],
                stride_c=out[0],
                weight_offset_elements=view.offset,
                output_target="new" if role == "q_absorb" else "attn_out",
                aten_prepare_clone=False,
            )
        )
    return rows


def known(metrics, key, read, write, formula=None):
    for f, value in (("logical_read", read), ("logical_write", write)):
        m = metrics[key, f]
        require(
            (m["status"], m["unit"], m["value"], m["known_subtotal"]) == ("known", "B", value, None)
            and (formula is None or m["formula_ref"] == formula),
            (key, f),
        )


def check_layer(i, ts, stores, aliases, inputs, metrics, nodes):
    p = f"{PHASE}.layer.{i:03d}.attention."
    bank = p + "kv_b_weight"
    sid = bank + ".storage"
    cap = stores[sid]["capacity"]
    require(
        stores[sid]["category"] == "weight"
        and (cap["status"], cap["unit"], cap["value"]) == ("known", "B", 25165824)
        and aliases[sid] == {bank, p + "w_uk.out", p + "w_uv.out"}
        and ts[bank]["storage_id"] == sid
        and ts[bank]["stored_shape"]["value"] == [24576, 512]
        and ts[bank]["storage_dtype"]["value"] == "BF16"
        and ts[bank]["shape"]["value"] == [512, 96, 256],
        bank,
    )
    q = ts[p + "q_nope.out"]
    pv = ts[p + "pv.out"]
    require(
        q["storage_id"] == p + "q_b_proj.out.storage"
        and q["storage_dtype"]["value"] == "BF16"
        and q["stored_shape"]["value"] == [96, 128]
        and "行跨度 384 B" in q["evidence"][0]["explanation"]
        and pv["storage_id"] == p + "pv.out.storage"
        and pv["storage_dtype"]["value"] is None
        and inputs[p + "q_concat"] == {p + "q_absorb.out", p + "q_shared.out"}
        and inputs[p + "gate_mul"] == {p + "flatten.out", p + "output_sigmoid.out"},
        "boundaries",
    )
    known(metrics, p + "q_concat", 110592, 110592, CACHE)
    # pv's existing boundary includes a separate BF16 LSE. Only latent O feeds BMM2.
    known(metrics, p + "pv", 0, 96 * (512 + 1) * 2, CACHE)
    charge(metrics, p + "gate_mul", "logical_read", 49152)
    charge(metrics, p + "gate_mul", "logical_write", 24576)
    flat = ts[p + "flatten.out"]
    require(
        nodes[p + "flatten"] == "reshape"
        and flat["producer"] == p + "flatten"
        and inputs[p + "flatten"] == {p + "v_expand.out"}
        and flat["consumers"] == [p + "gate_mul"]
        and flat["storage_id"] == p + "v_expand.out.storage"
        and flat["shape"]["value"] == [1, 1, 12288]
        and flat["storage_dtype"]["value"] is flat["stored_shape"]["value"] is None,
        "flatten",
    )
    for f in ("logical_read", "logical_write"):
        charge(metrics, p + "flatten", f, None)
    rows = []
    for role, (src, weight, user, k, n, step) in BMM.items():
        key = p + role
        x, w, y = ts[p + src + ".out"], ts[p + weight + ".out"], ts[key + ".out"]
        dest = key + ".out.storage"
        peers = {key + ".out"}
        if role == "v_expand":
            peers.add(p + "flatten.out")
        require(
            nodes[p + weight] == "weight_view"
            and inputs[p + weight] == {bank}
            and w["producer"] == p + weight
            and w["storage_id"] == sid
            and w["consumers"] == [key]
            and w["storage_dtype"]["value"] == "BF16"
            and w["shape"]["value"] == w["stored_shape"]["value"] == [96, k, n],
            weight,
        )
        require(
            nodes[key] == "batched_matmul"
            and inputs[key] == {p + src + ".out", p + weight + ".out"}
            and x["producer"] == p + src
            and x["consumers"] == [key]
            and x["shape"]["value"] == [1, 1, 96, k]
            and y["producer"] == key
            and y["consumers"] == [p + user]
            and y["shape"]["value"] == [1, 1, 96, n]
            and all(y[f]["value"] is None for f in (*FIELDS, "stored_shape"))
            and y["storage_id"] == dest
            and aliases[dest] == peers
            and stores[dest]["category"] == "activation"
            and stores[dest]["capacity"]["status"] == "unknown",
            key,
        )
        mac = 96 * k * n
        reads = 2 * (mac + 96 * k)
        size = 2 * 96 * n
        known(metrics, p + weight, 0, 0)
        known(metrics, key, reads, size, PROJECTION)
        charge(metrics, key, "macs", mac)
        charge(metrics, key, "flops", 2 * mac)
        rows.append(
            dict(
                layer=i,
                node=key,
                role=role,
                storage=dest,
                aliases=json.dumps(sorted(peers)),
                conditional_dtype="BF16",
                rows=96,
                columns=n,
                input_stride_B=2 * step,
                output_stride_B=2 * n,
                allocation_B=size,
                logical_read_B=reads,
                logical_write_B=size,
                macs=mac,
                flops=2 * mac,
            )
        )
    return rows


def inspect(data, trial):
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
        == [326, 1324, 1462],
        "v15 precision",
    )

    rows = [
        row for i in LAYERS for row in check_layer(i, ts, stores, aliases, inputs, metrics, nodes)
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
            stores[row["storage"]]["capacity"] = dict(
                status="known",
                unit="B",
                value=row["allocation_B"],
                known_subtotal=None,
                reason=None,
                formula_ref="F09-I-trial",
                evidence=dict(
                    status="conditional",
                    reference="docs/M2_F09_MLA_BMM_REVIEW.md",
                    explanation="BF16 有效输出，仅供结构核验。",
                    assumptions=["单步未分片 Decode。"],
                ),
            )
            for tid in json.loads(row["aliases"]):
                t = ts[tid]
                dims = [1, 12288] if tid.endswith(".flatten.out") else [96, row["columns"]]
                t["stored_shape"] = dict(value=dims, reason=None)
                t["storage_dtype"] = dict(value="BF16", reason=None)
        WorkloadIR.model_validate(ir)
        require(
            sum(stores[row["storage"]]["capacity"]["value"] for row in rows) == 2949120,
            "trial capacities",
        )
        require(sum(ts[k + ".out"]["storage_dtype"]["value"] is None for k in keys) == 278, "trial")
    return rows


def scene(args):
    root, mode, name, sha = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_linear_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, MLALinearProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["formats_and_conditions"]["activation_access_case"]["value"]
        == "k3_single_row_split_mla_direct_marlin_v1"
        and s["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode
        and s["formats_and_conditions"]["mla_linear_case"]["value"] == "k3_split_mla_bf16_v1"
        and s["formats_and_conditions"]["mla_case"]["value"] == "k3_dense_triton_bf16_cold_v1"
        and s["formats_and_conditions"]["decode_context_parallel_size"]["value"] == "1"
        and s["formats_and_conditions"]["mla_attention_backend"]["value"] == "TRITON_MLA"
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-27-mla-linear"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data, name == "baseline")


def verify_candidates(items, prior):
    require(
        len(items) == len(prior) == 48 and {r["node"] for r in items} == prior.keys(), "coverage"
    )
    require(len({r["storage"] for r in items}) == 48, "cross-layer alias")
    for row in items:
        old = prior[row["node"]]
        require(
            row["storage"] == old["storage"]
            and row["aliases"] == old["aliases"]
            and not old["conditional_dtype"],
            row["node"],
        )


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09i_v15_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    raw = _read_verified(outputs / "m2f09/remaining/final/outputs.csv", LEDGER, 1024**2)
    prior = {
        r["node"]: r for r in csv.DictReader(io.StringIO(raw.decode())) if r["group"] == "mla_bmm"
    }
    refs = verify(Path("sources"), outputs)
    args = [(outputs / "m2f09/v15", *case.split("-"), sha) for case, sha in cases.items()]
    common = None
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            if common is None:
                verify_candidates(items, prior)
                common = items
            require(items == common, case)
            print(case, "ok", flush=True)
    require(common is not None, "empty matrix")
    require(
        sum(r["logical_read_B"] for r in common) == 606928896
        and sum(r["logical_write_B"] for r in common) == 2949120
        and sum(r["macs"] for r in common) == 301989888,
        "F03 totals",
    )

    summary = dict(
        scope="F09-I",
        inputs=cases,
        sources=refs,
        prior_outputs_sha256=LEDGER,
        execution_verified=False,
        product_updated=False,
        conditional_bf16=len(common),
        flatten_views=24,
        storage_unknown_if_adopted=278,
        storage_count=17033,
        existing_read_B=sum(r["logical_read_B"] for r in common),
        existing_write_B=sum(r["logical_write_B"] for r in common),
        existing_macs=sum(r["macs"] for r in common),
        additional_logical_traffic_B=0,
        library_scratch_B=None,
        global_peak_B=None,
    )
    plans = layouts()
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("projections", common), ("layouts", plans)]:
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
