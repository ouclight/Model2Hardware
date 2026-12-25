"""F09-H. Audit split MLA projections on pinned v14 graphs without changing the product."""

import argparse
import ast
import csv
import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evals.m2.audit_f09_contractions import FIELDS
from evals.m2.audit_f09_ffn import charge
from evals.m2.audit_f09_merge import HISTORY, PHASE
from evals.m2.audit_f09_remaining import OPS, evidence
from model2hardware.activation_analysis import trace_prefix
from model2hardware.attention_flow import plan
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.contracts import WorkloadIR
from model2hardware.mla_activation import evidence as mla_evidence
from model2hardware.runtime_profile import ExpertWorkspaceProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified, load_kimi3_sources

INPUTS = "b231b83469c3ef1d328074d37aeabf1bd838490e9fd6f29c694976a2d4ab8a60"
LAYERS = (*range(3, 92, 4), 92)
SHAPES = {
    "q_a_proj": (7168, 1536),
    "kv_a_proj": (7168, 576),
    "g_proj": (7168, 12288),
    "q_b_proj": (1536, 18432),
    "o_proj": (12288, 7168),
}
SOURCES = {
    "vllm/models/kimi_k3/nvidia/low_latency_gemm.py": (
        "78931fb34383537cc89bc6b91f772d1271a4ee3cd9169c18c5e544a00c98f041"
    ),
    "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py": (
        "f7056a5c64e669235dc025e438a4373f7eb0d259aaedc046f04efdedb98587a6"
    ),
    "vllm/model_executor/layers/linear.py": (
        "8d60067354890c880174f225d19f1b405bf86158587067f2fa86d8ee00cdd2f2"
    ),
}
# Relative to the activation allocation, not the merged input weight.
# (owner, rows, byte offset, row payload, row stride)
VIEWS = {
    "q_a_proj": ("fused_qkv_a_proj", 1, 0, 3072, 4224),
    "kv_a_proj": ("fused_qkv_a_proj", 1, 3072, 1152, 4224),
    "kv_latent": ("fused_qkv_a_proj", 1, 3072, 1024, 4224),
    "kv_shared": ("fused_qkv_a_proj", 1, 4096, 128, 4224),
    "g_proj": ("g_proj", 1, 0, 24576, 24576),
    "q_b_proj": ("q_b_proj", 1, 0, 36864, 36864),
    "q_heads": ("q_b_proj", 96, 0, 384, 384),
    "q_nope": ("q_b_proj", 96, 0, 256, 384),
    "q_shared": ("q_b_proj", 96, 256, 128, 384),
    "o_proj": ("o_proj", 1, 0, 14336, 14336),
}
USERS = {
    "q_a_proj": ["q_norm.square", "q_norm.normalize"],
    "kv_a_proj": ["kv_latent", "kv_shared"],
    "g_proj": ["output_sigmoid"],
    "q_b_proj": ["q_heads"],
    "kv_latent": ["kv_norm.square", "kv_norm.normalize"],
    "kv_shared": ["kv_concat"],
    "q_heads": ["q_nope", "q_shared"],
    "q_nope": ["q_absorb"],
    "q_shared": ["q_concat"],
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-H mismatch: {label}")


def partitions(views):
    # Validate alternative descriptions separately to avoid summing parent and child.
    for roles, size in [
        (("q_a_proj", "kv_a_proj"), 4224),
        (("q_a_proj", "kv_latent", "kv_shared"), 4224),
        (("q_nope", "q_shared"), 36864),
        (("q_heads",), 36864),
    ]:
        spans = []
        next_offset = 0
        for role in roles:
            owner, count, start, width, stride = views[role]
            require(start == next_offset, "slice order")
            next_offset += width
            require(
                owner == ("q_b_proj" if size == 36864 else "fused_qkv_a_proj")
                and count == (96 if size == 36864 else 1)
                and stride * count == size,
                role,
            )
            spans.extend((i * stride + start, i * stride + start + width) for i in range(count))
        cursor = 0
        for begin, end in sorted(spans):
            require(begin == cursor and end > begin, "slice overlap or gap")
            cursor = end
        require(cursor == size, "end")


def dispatch(raw):
    tables = {}
    for stmt in ast.parse(raw).body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id.startswith("KIMI_K3_PROJECTIONS")
        ):
            require(isinstance(stmt.value, ast.Dict), "dispatch dictionary")
            tables[stmt.target.id] = {
                ast.literal_eval(k): v
                for k, v in zip(stmt.value.keys, stmt.value.values, strict=True)
            }
    require(
        set(tables)
        == {"KIMI_K3_PROJECTIONS", "KIMI_K3_PROJECTIONS_SM100", "KIMI_K3_PROJECTIONS_SM90"},
        "tables",
    )
    for name, entries in tables.items():
        keys = set(entries)
        require(
            (2112, 7168) in keys and keys.isdisjoint({(12288, 7168), (18432, 1536), (7168, 12288)}),
            name,
        )
        call = entries[2112, 7168]
        require(
            isinstance(call, ast.Call)
            and len(call.args) >= 3
            and [ast.literal_eval(a) for a in call.args[:2]] == [2112, 7168],
            name,
        )
        if name.endswith("SM90"):
            cfg = ast.literal_eval(call.args[3])[0]
            require(ast.unparse(call.func) == "_sm90_spec" and cfg == (224, 2, 4, 8), name)
        elif name.endswith("SM100"):
            require(ast.unparse(call.args[3].elts[0]) == "(1, _cute(1, 224, 3, 2))", name)
        else:
            require(len(call.args) == 3 and ast.unparse(call.args[2]) == "_M1_TO_16", name)
    return {"SM90": "cute", "SM100": "cute", "SM103": "dsv3_fused_a", "SM107": "dsv3_fused_a"}


def verify(root, outputs):
    kda, refs = evidence(root, outputs)
    require(set(range(93)) - kda == set(LAYERS), "schedule")
    refs["mla"] = mla_evidence(root)
    refs["linear_files"] = SOURCES
    for name, sha in SOURCES.items():
        raw = _read_verified(root / "runtimes/vllm" / refs["vllm"] / name, sha, 1024**2)
        if name.endswith("low_latency_gemm.py"):
            refs["qkv_m1_candidates"] = dispatch(raw)
    require(
        set(refs["skinny_shapes"]).isdisjoint(
            {(2112, 7168), (12288, 7168), (18432, 1536), (7168, 12288)}
        ),
        "generic skinny",
    )
    model = load_kimi3_sources(root)
    c = model.text_config
    require(
        c["mla_use_output_gate"] is True
        and c["mla_use_nope"] is True
        and [
            c[k]
            for k in (
                "hidden_size",
                "q_lora_rank",
                "kv_lora_rank",
                "qk_rope_head_dim",
                "qk_nope_head_dim",
                "num_attention_heads",
                "v_head_dim",
            )
        ]
        == [7168, 1536, 512, 64, 128, 96, 128],
        "MLA configuration",
    )
    prefix = trace_prefix(
        ["KDA" if i in kda else "MLA" for i in range(93)],
        c["attn_res_block_size"],
        seed_dtype="BF16",
        linear_preserves=True,
    )
    cp = model.checkpoint
    for i in LAYERS:
        require(prefix[i]["attention_input_dtype"] == "BF16", i)
        for role, (k, n) in SHAPES.items():
            ck = "kv_a_proj_with_mqa" if role == "kv_a_proj" else role
            base = f"language_model.model.layers.{i}.self_attn.{ck}"
            w = cp.entries[base + ".weight"]
            require(
                w.shape == (n, k)
                and w.dtype == "BF16"
                and w.nbytes == 2 * n * k
                and w.header in cp.files
                and not any(
                    base + x in cp.entries for x in (".bias", ".weight_scale", ".weight_packed")
                ),
                base,
            )
    return refs


def check_layer(i, ts, stores, aliases, inputs, metrics, nodes, mode):
    layer = f"{PHASE}.layer.{i:03d}."
    p = layer + "attention."
    shared = p + "fused_qkv_a_proj.out.storage"
    require(shared not in stores and shared not in aliases, "candidate collision")
    require(mode in ("fused", "materialized"), "sigmoid case")
    for target, parents in {
        "gate_mul": ["flatten", "output_sigmoid"],
        "output_sigmoid": ["g_proj"],
        "kv_concat": ["kv_norm.affine", "kv_shared"],
    }.items():
        require(inputs[p + target] == {p + x + ".out" for x in parents}, target)
    result = []
    for role, (owner, count, start, width, stride) in VIEWS.items():
        key = p + role
        y = ts[key + ".out"]
        sid = p + ("q_b_proj" if role == "q_heads" else role) + ".out.storage"
        peers = (
            {p + "q_heads.out", p + "q_b_proj.out"}
            if role in ("q_heads", "q_b_proj")
            else {key + ".out"}
        )
        users = (
            [p + u for u in USERS[role]] if role != "o_proj" else [layer + "attention_prefix.add"]
        )
        dims = ([count] if count > 1 else []) + [width // 2]
        require(
            y["producer"] == key
            and y["shape"]["value"] == [1, 1, *dims]
            and y["consumers"] == users
            and y["storage_id"] == sid
            and aliases[sid] == peers
            and stores[sid]["category"] == "activation"
            and stores[sid]["capacity"]["status"] == "unknown"
            and y["stored_shape"]["value"] is None
            and y["storage_dtype"]["value"] is None,
            key,
        )
        if role in SHAPES:
            k, n = SHAPES[role]
            src = {"q_b_proj": p + "q_norm.affine", "o_proj": p + "gate_mul"}.get(
                role, layer + "pre_attention.cast_back"
            )
            weight = ts[key + ".weight"]
            bank = role if role in ("q_b_proj", "o_proj") else "fused_qkv_a_g_proj"
            require(
                nodes[key] == "matmul"
                and inputs[key] == {src + ".out", key + ".weight"}
                and ts[src + ".out"]["shape"]["value"] == [1, 1, k]
                and n * 2 == width
                and all(y[f]["value"] is None for f in FIELDS)
                and weight["storage_id"] == p + bank + ".weight.storage"
                and weight["shape"]["value"] == [k, n]
                and weight["stored_shape"]["value"] == [n, k]
                and weight["storage_dtype"]["value"] == "BF16"
                and weight["role"] == "weight",
                key,
            )
            charge(metrics, key, "macs", k * n)
            charge(metrics, key, "flops", 2 * k * n)
            charge(metrics, key, "logical_read", 2 * k * n + (0 if role == "kv_a_proj" else 2 * k))
            charge(metrics, key, "logical_write", None if role == "kv_a_proj" else stride)
        else:
            src = (
                "kv_a_proj"
                if role.startswith("kv_")
                else "q_b_proj"
                if role == "q_heads"
                else "q_heads"
            )
            require(
                nodes[key] == ("reshape" if role == "q_heads" else "slice")
                and inputs[key] == {p + src + ".out"},
                key,
            )
            for f in ("logical_read", "logical_write"):
                charge(metrics, key, f, None)
        result.append(
            dict(
                layer=i,
                node=key,
                role=role,
                storage=sid,
                candidate_storage=p + owner + ".out.storage",
                conditional_dtype="BF16",
                rows=count,
                offset_B=start,
                row_slice_B=width,
                stride_B=stride,
                payload_B=count * width,
                allocation_B=count * stride,
                write_owner=p + ("q_a_proj" if owner == "fused_qkv_a_proj" else owner),
            )
        )
    for role, r, w in [
        ("output_sigmoid", 24576, 24576),
        ("gate_mul", 49152, 24576),
        ("q_norm.affine", 6144, 3072),
        ("kv_norm.affine", 2048, 1024),
    ]:
        if role == "output_sigmoid" and mode == "fused":
            r = w = None
        charge(metrics, p + role, "logical_read", r)
        charge(metrics, p + role, "logical_write", w)
    return result


def inspect(data, mode, trial):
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
        == [446, 1324, 1462],
        "v14 precision",
    )

    rows = [
        row
        for i in LAYERS
        for row in check_layer(i, ts, stores, aliases, inputs, metrics, nodes, mode)
    ]
    if trial:
        orphans = stores.keys() - aliases.keys()
        # Test redirects only. WorkloadIR validates the graph during construction.
        for row in rows:
            ts[row["node"] + ".out"]["storage_id"] = row["candidate_storage"]
        for i in LAYERS:
            p = f"{PHASE}.layer.{i:03d}.attention."
            base = stores.pop(p + "q_a_proj.out.storage")
            base["id"] = p + "fused_qkv_a_proj.out.storage"
            stores[base["id"]] = base
            for role in ("kv_a_proj", "kv_latent", "kv_shared", "q_nope", "q_shared"):
                del stores[p + role + ".out.storage"]
        refs = {t["storage_id"] for t in ts.values()}
        require(
            len(stores) == 17033 and len(orphans) == 327 and stores.keys() - refs == orphans,
            "orphans",
        )
        ir["storages"] = list(stores.values())
        WorkloadIR.model_validate(ir)
    return rows


def scene(args):
    root, mode, name, sha = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_workspace_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, ExpertWorkspaceProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["formats_and_conditions"]["activation_access_case"]["value"]
        == "k3_single_row_split_mla_direct_marlin_v1"
        and s["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-26-expert-workspace"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data, mode, name == "baseline")


def verify_candidates(items, prior):
    projected = {r["node"]: r for r in items if r["role"] in SHAPES}
    require(
        len(items) == 240
        and len(projected) == len(prior) == 120
        and projected.keys() == prior.keys(),
        "coverage",
    )
    for key, r in projected.items():
        require(r["storage"] == prior[key]["storage"] and not prior[key]["conditional_dtype"], key)
    for i in LAYERS:
        group = [r for r in items if r["layer"] == i]
        owners = {r["candidate_storage"]: r["allocation_B"] for r in group}
        require(
            len(owners) == 4
            and sum(owners.values()) == 80000
            and all(owners[r["candidate_storage"]] == r["allocation_B"] for r in group),
            i,
        )


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09h_v14_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    ledger_sha = "785c3fe632ff24560e0a56fddc76195c31b48ec6802f3be67ef1e8a70303fa46"
    raw = _read_verified(outputs / "m2f09/remaining/final/outputs.csv", ledger_sha, 1024**2)
    prior = {
        r["node"]: r
        for r in csv.DictReader(io.StringIO(raw.decode()))
        if r["group"] == "mla_linear"
    }
    refs = verify(Path("sources"), outputs)
    partitions(VIEWS)
    for materialized in (False, True):
        split = plan(True, materialized)
        for name, view in split["projection_views"].items():
            _, _, offset, width, _ = VIEWS[name]
            require(view == ["gate" if name == "g_proj" else "qkv", offset, width], name)
    args = [(outputs / "m2f09/v14", *case.split("-"), sha) for case, sha in cases.items()]
    common = None
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            if common is None:
                verify_candidates(items, prior)
                common = items
            require(items == common, case)
            print(case, "ok", flush=True)
    require(common is not None, "empty matrix")
    projected = [r for r in common if r["role"] in SHAPES]
    views = [r for r in common if r["role"] not in SHAPES]
    summary = dict(
        scope="F09-H",
        inputs=cases,
        sources=refs,
        prior_outputs_sha256=ledger_sha,
        execution_verified=False,
        product_updated=False,
        projections=len(projected),
        views=len(views),
        conditional_bf16=sum(r["conditional_dtype"] == "BF16" for r in projected),
        projection_writes_per_layer_B=80000,
        projection_writes_per_token_B=24 * 80000,
        projected_storage_unknown_if_adopted=326,
        candidate_storage_count=17033,
        unreferenced_storage_count=327,
        global_peak_B=None,
        additional_logical_traffic_B=0,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("projections", projected), ("views", views)]:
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
