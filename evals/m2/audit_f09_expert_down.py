"""F09-L: separate Marlin internal Down, weighted writeback and top-k reduction."""

import argparse
import csv
import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evals.m2.audit_f09_contractions import FIELDS
from evals.m2.audit_f09_expert_workspace import check_layout, plan, rows, verify
from evals.m2.audit_f09_ffn import charge
from evals.m2.audit_f09_merge import HISTORY, PHASE
from evals.m2.audit_f09_mla_bmm import LEDGER
from evals.m2.audit_f09_remaining import OPS
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.runtime_profile import KDARecurrenceProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

INPUTS = "89b9afabf0ea7c0e6b915175e81d867e9cc40247cd768fbe97066657e5511523"
ACCESS = "docs/M2_F07_INTEGRATION_SPEC.md#31-条件增量"
MARLIN = "csrc/moe/marlin_moe_wna16/"
WRAPPER = "vllm/model_executor/layers/fused_moe/experts/marlin_moe.py"
REDUCTION = "csrc/moe/moe_align_sum_kernels.cu"
SOURCES = {
    WRAPPER: "29e04ba6bf91193c6cb0c25708c6d18ebc7628490e070d02998fee9b8a503c42",
    MARLIN + "ops.cu": "1b4728cb3c00ecc1c47fe592ba31a835d6e3bd0dd1f203c7ca241464567ca49c",
    MARLIN
    + "marlin_template.h": "859b4dc5d242c0a7b1799680eca44c13a5fbfc319738d29c429b357d7b6d7d54",
    REDUCTION: "bc362844967500ad76b5ad063664c3968e766debca1dd549514860f3ff3f0710",
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-L mismatch: {label}")


def source_sites(wrapper, binding, kernel, reduction):
    def ordered(src, *sites):
        lines = []
        offset = 0
        for site in sites:
            pos = src.find(site, offset)
            require(pos >= 0, site)
            lines.append(src.count("\n", 0, pos) + 1)
            offset = pos + len(site)
        return lines

    dispatch = reduction[reduction.index("#define LAUNCH_MOE_SUM_VEC") :]
    require("case 16:" not in dispatch.split("#undef LAUNCH_MOE_SUM_VEC")[0], "top16 dispatch")
    return dict(
        wrapper=ordered(
            wrapper,
            "output = intermediate_cache3",
            "output = ops.moe_wna16_marlin_gemm(",
            "mul_topk_weights=mul_topk_weights_in_gemm2 and not apply_router_weight_on_input",
            "use_atomic_add=False",
            "use_fp32_reduce=True",
            "assert topk_weights.dtype == torch.float32",
            "output=None,",
            ").view(-1, topk, K)",
            "return moe_sum(moe_output, output, topk_ids, expert_map)",
            "if ctx is None:",
            "self.moe_sum(input, output, topk_ids, expert_map)",
            "moe_sum=finalize_expert_output",
            "mul_topk_weights_in_gemm2=not hooked",
            "ops.moe_sum(input, output)",
        ),
        binding=ordered(
            binding,
            "const float* topk_weights_ptr",
            "c_type_id = vllm::kBFloat16.id()",
            "return c;",
        ),
        kernel=ordered(
            kernel,
            "using Cdtype = MarlinScalarType<c_type_id>",
            "int idx = sh_block_sorted_ids[threadIdx.x]",
            "float topk_weight_tmp = topk_weights_ptr[idx]",
            "Cdtype::num2num2(Cdtype::float2num(topk_weight_tmp))",
            "auto write_result",
            "Cdtype::nums2num2(Cdtype::float2num(c0), Cdtype::float2num(c1))",
            "((c_scalar_t*)sh_red)[idx] = res.x",
            "if (row < block_num_valid_tokens)",
            "int64_t sorted_row = sh_block_sorted_ids[row]",
            "true_idx = sorted_row * c_gl_stride + c_gl_wr % c_gl_stride",
            "topk_weight_score = sh_block_topk_weights[row]",
            "sh_red_half2[a] = __hmul2(sh_red_half2[a], topk_weight_score)",
            "C[true_idx] = *reinterpret_cast<int4*>(sh_red_half2)",
            "if (last || use_atomic_add)",
            "write_result(last)",
        ),
        reduction=ordered(
            reduction,
            "void moe_sum_vec_dynamic_kernel(",
            "float acc[VEC]",
            "for (int k = 0; k < topk; ++k)",
            "acc[j] += static_cast<float>(packed.val[j])",
            "outp.val[j] = static_cast<scalar_t>(acc[j])",
            "void moe_sum_scalar_kernel(",
            "float x = 0.f",
            "x += static_cast<float>(",
            "out[token_idx * d + idx] = static_cast<scalar_t>(x)",
            "void moe_sum(",
            "#define LAUNCH_MOE_SUM_VEC",
            "const bool can_vec",
            "default:",
            "moe_sum_vec_dynamic_kernel<scalar_t, int32_t, false>",
            "moe_sum_scalar_kernel<scalar_t, int32_t, false>",
        ),
    )


def spans():
    # Route slots are positions in top-k order, never fixed expert IDs.
    return [
        dict(
            slot=i,
            weight_offset_B=i * 4,
            local_start_B=i * 7168,
            local_end_B=(i + 1) * 7168,
            manager_start_B=114688 + i * 7168,
            manager_end_B=114688 + (i + 1) * 7168,
        )
        for i in range(16)
    ]


def check_layer(i, ts, stores, aliases, inputs, metrics, nodes):
    f = f"{PHASE}.layer.{i:03d}.ffn."
    b = f + "selected_experts."
    ids = f + "router.topk.out"
    route = f + "router.runtime_routing.out"
    view = b + "weight_view.out"
    require(
        ts[ids]["storage_dtype"]["value"] == "INT32"
        and ts[ids]["shape"]["value"] == [1, 1, 16]
        and ts[route]["storage_dtype"]["value"] == ts[view]["storage_dtype"]["value"] == "FP32"
        and ts[route]["shape"]["value"] == [1, 1, 16]
        and ts[view]["shape"]["value"] == [1, 1, 16, 1]
        and ts[route]["storage_id"] == ts[view]["storage_id"] == route + ".storage"
        and aliases[route + ".storage"] == {route, view}
        and nodes[b + "weight_view"] == "reshape"
        and inputs[b + "weight_view"] == {route}
        and ts[view]["consumers"] == [b + "weighted"],
        "routing",
    )
    d, w, c = [b + x for x in ("down_proj", "weighted", "combine")]
    require(
        ts[b + "situ.cast_back.out"]["consumers"] == [d]
        and ts[b + "situ.cast_back.out"]["shape"]["value"] == [1, 1, 16, 3072]
        and ts[b + "down_format.out"]["shape"]["value"] == [16, 3072, 3584]
        and ts[b + "down_format.out"]["consumers"] == [d]
        and inputs[b + "down_gather"] == {b + "down_bank", ids},
        "GEMM2",
    )
    for key, op, args, users, macs, flops, read, write in [
        (
            d,
            "expert_batched_matmul",
            {b + "situ.cast_back.out", b + "down_format.out"},
            [w],
            176160768,
            352321536,
            98304,
            114688,
        ),
        (w, "multiply", {d + ".out", view}, [c], 0, 57344, None, None),
        (
            c,
            "reduce_sum",
            {w + ".out", ids},
            [f + "routed_norm.square", f + "routed_norm.normalize"],
            0,
            53760,
            114688,
            7168,
        ),
    ]:
        tid = key + ".out"
        t = ts[tid]
        sid = tid + ".storage"
        require(
            nodes[key] == op
            and inputs[key] == args
            and t["producer"] == key
            and sorted(t["consumers"]) == sorted(users)
            and t["shape"]["value"] == ([1, 1, 3584] if key == c else [1, 1, 16, 3584])
            and [t[k]["value"] for k in FIELDS]
            == ([None, "BF16", "FP32"] if key == d else [None, None, None])
            and t["stored_shape"]["value"] is None
            and t["storage_id"] == sid
            and aliases[sid] == {tid}
            and stores[sid]["category"] == "activation"
            and stores[sid]["capacity"]["status"] == "unknown",
            key,
        )
        for field, value in (
            ("macs", macs),
            ("flops", flops),
            ("logical_read", read),
            ("logical_write", write),
        ):
            charge(metrics, key, field, value)
            if field.startswith("logical") and value is not None:
                require(metrics[key, field]["formula_ref"] == ACCESS, key)
    return dict(
        layer=i,
        node=d,
        storage=d + ".out.storage",
        down_materialization="internal_before_weighting",
        down_storage_dtype=None,
        weighted_node=w,
        weighted_storage=w + ".out.storage",
        weighted_dtype="BF16",
        weighted_shape="[16,3584]",
        write_owner=d,
        weighted_payload_B=114688,
        combine_node=c,
        combine_storage=c + ".out.storage",
        combine_accumulator="FP32",
        combine_dtype="BF16",
        combine_shape="[1,3584]",
        combine_payload_B=7168,
    )


def inspect(data, layers):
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
        == [254, 1324, 1462],
        "v18 precision",
    )

    rows = [check_layer(i, ts, stores, aliases, inputs, metrics, nodes) for i in layers]

    require(
        len(stores) == 17033
        and len(stores.keys() - aliases.keys()) == 327
        and aliases.keys() <= stores.keys(),
        "storage inventory",
    )
    return rows


def scene(args):
    root, mode, name, sha, layers = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_kda_recurrence_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, KDARecurrenceProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["formats_and_conditions"]["activation_access_case"]["value"]
        == "k3_single_row_split_mla_direct_marlin_v1"
        and s["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode
        and all(
            s["formats_and_conditions"][k]["value"] == v
            for k, v in {
                "kda_recurrence_case": "k3_packed_kda_internal_v1",
                "expert_workspace_case": "k3_marlin_bf16_strided_v1",
                "moe_backend": "marlin",
                "activation_case": "k3_f01_eager_marlin_v1",
                "routing_case": "k3_cuda_fused_single_group_v1",
            }.items()
        )
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-30-kda-recurrence"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data, layers)


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09l_v18_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    raw = _read_verified(outputs / "m2f09/remaining/final/outputs.csv", LEDGER, 1024**2)
    prior = {
        r["node"]: r
        for r in csv.DictReader(io.StringIO(raw.decode()))
        if r["group"] == "expert_fused_down"
    }
    root = Path("sources")
    refs = verify(root, outputs)
    check_layout(plan(), rows())
    layers = range(1, 93)
    refs["marlin_files"] = SOURCES
    refs["runtime_commit"] = RUNTIME_COMMIT
    refs["sites"] = source_sites(
        *(
            _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / path, sha, 1024**2).decode()
            for path, sha in SOURCES.items()
        )
    )
    args = [(outputs / "m2f09/v18", *case.split("-"), sha, layers) for case, sha in cases.items()]
    common = None
    require(len(prior) == 92, "prior ledger")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            require(len(items) == 92 and {r["node"] for r in items} == prior.keys(), case)
            for row in items:
                old = prior[row["node"]]
                require(
                    row["storage"] == old["storage"]
                    and json.loads(old["aliases"]) == [row["node"] + ".out"]
                    and old["compute"] == "BF16"
                    and not old["conditional_dtype"]
                    and old["accumulation"] == "FP32",
                    case,
                )
            if common is None:
                common = items
            require(common == items, case)
            print(case, "ok", flush=True)
    require(common is not None, "missing results")
    summary = dict(
        scope="F09-L",
        inputs=cases,
        sources=refs,
        prior_outputs_sha256=LEDGER,
        execution_verified=False,
        product_updated=False,
        internal_down_outputs=len(common),
        storage_unknown=254,
        compute_unknown=1324,
        accumulation_unknown=1462,
        existing_weighted_write_B=sum(r["weighted_payload_B"] for r in common),
        existing_combine_write_B=sum(r["combine_payload_B"] for r in common),
        additional_output_traffic_B=0,
        per_layer=dict(
            route_weight_unique_payload_B=64,
            workspace_request_B=311296,
            weighted_offset_B=114688,
            weighted_stride_B=7168,
        ),
        spill_B=None,
        global_peak_B=None,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("down", common), ("slots", spans())]:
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
