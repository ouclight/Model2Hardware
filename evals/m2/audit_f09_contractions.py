"""F09-D: inventory v10 contraction outputs and verify both MoE projection branches."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from evals.m2.audit_f09_merge import CHAIN, HISTORY, PHASE, proof, sources
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.linear_path_analysis import native_linear_case, plan_shapes
from model2hardware.loading_analysis import normalize_case
from model2hardware.mlp_analysis import ignored
from model2hardware.runtime_profile import MergeProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified, load_kimi3_sources
from model2hardware.torch_linear_sources import COMMIT

CUDA = "cff325a8dddc4afe8ee60a2a224e183fe2ad6007e34de4a4bdc9cee70f54fdfb"
INPUT = "d5d61528d4fbdbb08f6de13d95cb55074d7be098b4ec8a9102975cd7bd883587"
RECEIPTS = {
    "torch_cuda_mm_sources": CUDA,
    "linear_path_sources": "84ab3de298c043515061a301c059fa1d9deaf6d885386ea773b9844d91254198",
    "torch_linear_sources": "b1a217fb7905eb7f0764d77b167b1a59ccf5205796f13701138447140601d79e",
}
FIELDS = ("storage_dtype", "compute_dtype", "accumulation_dtype")
BRANCHES = {
    "shared.down_proj": ("shared.situ.cast_back", "shared_experts.down_proj", 6144),
    "routed_up_proj": ("routed_norm.affine", "routed_expert_up_proj", 3584),
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-D mismatch: {label}")


def verify_sources(root):
    refs = sources(root)
    plans = None
    for name, sha in RECEIPTS.items():
        receipt = json.loads(_read_verified(Path("evals/m2") / (name + ".json"), sha, 16384))
        torch = name.startswith("torch_")
        commit = COMMIT if torch else refs["vllm"]
        require(receipt["commit"] == commit, name)
        for item in receipt["files"]:
            file = root / "runtimes" / ("pytorch" if torch else "vllm") / commit / item["path"]
            data = _read_verified(file, item["sha256"], item["bytes"])
            require(len(data) == item["bytes"], item["path"])
            if file.name == "skinny_gemm_plans.py":
                plans = plan_shapes(data.decode())
            if item["path"] == "requirements/cuda.txt":
                require(b"torch==2.14.0" in data.splitlines(), "CUDA dependency")
    require(plans and not any((7168, k) in plans for _, _, k in BRANCHES.values()), "skinny GEMM")
    return dict(**refs, receipts=RECEIPTS, skinny_shapes=plans)


def parameters(root, outputs):
    table = json.loads(_read_verified(outputs / "m2f01/table/verified/chain.json", CHAIN, 1024**2))
    model = load_kimi3_sources(root)
    cfg = model.text_config
    q = cfg["quantization_config"]
    require(
        cfg["hidden_size"] == 7168
        and cfg["routed_expert_hidden_size"] == 3584
        and cfg["moe_intermediate_size"] * cfg["num_shared_experts"] == 6144
        and cfg["routed_scaling_factor"] == 1
        and normalize_case(q, "KimiK3ForConditionalGeneration")["hook_applies"]
        and len(table["layers"]) == 92
        and table["backend_selected"] is None,
        "producer premises",
    )
    checkpoint = model.checkpoint
    weights = {}
    for i, row in enumerate(table["layers"], 1):
        proof(row, i)
        for branch, (_, suffix, k) in BRANCHES.items():
            prefix = f"language_model.model.layers.{i}.block_sparse_moe." + suffix
            entry = checkpoint.entries[prefix + ".weight"]
            require(
                entry.dtype == "BF16"
                and entry.shape == (7168, k)
                and entry.nbytes == 2 * 7168 * k
                and entry.header in checkpoint.files
                and all(
                    prefix + x not in checkpoint.entries
                    for x in (".weight_packed", ".weight_scale", ".bias")
                )
                and (branch != "shared.down_proj" or ignored(prefix, q["ignore"])),
                prefix,
            )
            weights[row["node_id"] + "." + branch] = entry.name
    return {i - 1 for i in cfg["linear_attn_config"]["kda_layers"]}, weights


def family(key, kda):
    suffix = key.removeprefix(PHASE + ".")
    if suffix == "lm_head.projection":
        return suffix
    _, layer, part, role = suffix.split(".", 3)
    if part == "attention":
        return ("KDA." if int(layer) in kda else "MLA.") + role
    require(part == "ffn", key)
    return ("dense." if layer == "000" else "MoE.") + role


def projection(key, branch, inputs, tensors, stores, aliases, metrics):
    prefix = key.removesuffix(branch)
    src, _, k = BRANCHES[branch]
    x = prefix + src + ".out"
    w = key + ".weight"
    out = key + ".out"
    merge = prefix + "merge"
    t = tensors[out]
    weight = tensors[w]
    sid = t["storage_id"]
    require(
        inputs[key] == {x, w}
        and tensors[x]["producer"] == prefix + src
        and tensors[x]["shape"]["value"] == [1, 1, k]
        and weight["role"] == "weight"
        and weight["shape"]["value"] == [k, 7168]
        and weight["stored_shape"]["value"] == [7168, k]
        and weight["storage_dtype"]["value"] == "BF16"
        and t["shape"]["value"] == [1, 1, 7168]
        and t["producer"] == key
        and t["consumers"] == [merge]
        and t["role"] == "intermediate"
        and sid == out + ".storage"
        and aliases[sid] == 1
        and stores[sid]["category"] == "activation"
        and stores[sid]["capacity"]["status"] == "unknown"
        and all(t[f]["value"] is None for f in (*FIELDS, "stored_shape"))
        and inputs[merge] == {prefix + b + ".out" for b in BRANCHES}
        and tensors[merge + ".out"]["storage_dtype"]["value"] == "BF16",
        key,
    )
    mac = k * 7168
    for node, field, amount in [
        (key, "macs", mac),
        (key, "flops", 2 * mac),
        (key, "logical_read", 2 * (mac + k)),
        (key, "logical_write", 14336),
        (key, "resident_capacity", 2 * mac),
        (merge, "logical_read", 28672),
        (merge, "logical_write", 14336),
    ]:
        m = metrics[node, field]
        if field in ("macs", "flops"):
            require(
                m["status"] == "known"
                and m["value"] == amount
                and m["unit"] == ("MAC" if field == "macs" else "FLOPs"),
                (node, field),
            )
        else:
            require(
                m["status"] == "incomplete"
                and m["value"] is None
                and m["unit"] == "B"
                and m["known_subtotal"] == amount,
                (node, field),
            )
    case = native_linear_case("BF16", matching_weight=True, native_2d_no_bias_no_overrides=True)
    return dict(
        node=key,
        input=x,
        storage=sid,
        consumer=merge,
        k=k,
        macs=mac,
        flops=2 * mac,
        existing_read_B=2 * (mac + k),
        existing_write_B=14336,
        conditional_payload_B=14336,
        conditional_stored_shape=[1, 7168],
        conditional_storage_dtype=case["output_storage_dtype"],
        compute_dtype=None,
        accumulation_dtype=None,
    )


def inventory(data, kda, weights):
    ir = data["ir"]
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {s["id"]: s for s in ir["storages"]}
    aliases = Counter(t["storage_id"] for t in ir["tensors"])
    inputs = defaultdict(set)
    for t in ir["tensors"]:
        for user in t["consumers"]:
            inputs[user].add(t["id"])
    nodes = {n["id"]: n for n in ir["nodes"]}
    metrics = {(r["node_id"], r["name"]): r["metric"] for r in data["analysis"]["metrics"]}
    keys = {
        n
        for (n, f), m in metrics.items()
        if f == "macs" and (m["formula_ref"] or "").endswith("/F-C-CONTRACT-1")
    }
    require(
        len(keys) == 1738
        and keys
        == {
            k
            for k, n in nodes.items()
            if n["operator"]
            in ("matmul", "state_matvec", "expert_batched_matmul", "batched_matmul")
        },
        "contract set",
    )
    rows = []
    targets = []
    for key in sorted(keys):
        t = tensors[key + ".out"]
        require(t["producer"] == key and nodes[key]["support"] == "represented", key)
        row = dict(
            node=key,
            family=family(key, kda),
            operator=nodes[key]["operator"],
            **{f: t[f]["value"] for f in FIELDS},
        )
        rows.append(row)
        if key in weights:
            require(row["operator"] == "matmul", key)
            branch = key.split(".ffn.")[1]
            item = projection(key, branch, inputs, tensors, stores, aliases, metrics)
            targets.append(dict(**item, checkpoint=weights[key]))
    require(len(targets) == 184 and len({r["storage"] for r in targets}) == 184, "projection set")
    return rows, targets


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    return [
        dict(
            family=name,
            operator=items[0]["operator"],
            count=len(items),
            **{f + "_unknown": sum(r[f] is None for r in items) for f in FIELDS},
        )
        for name, items in sorted(groups.items())
    ]


def scene(path, case, sha, kda, weights):
    mode, name = case.split("-")
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_merge_{mode}.json"))
    data = json.loads(
        _read_verified(path / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(profile.activation, MergeProfile)
        and s["analysis_plan"] == profile.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == profile.sha256
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["current_tokens"] == s["batch_size"] == 1
        and data["semantic_coverage"] == "not_verified"
        and data["analysis"]["completeness"] == "partial"
        and data["analysis"]["formula_version"] == "m2-resource-22-merge-storage",
        case,
    )
    return inventory(data, kda, weights)


def audit(outputs, out):
    root = Path("sources")
    refs = verify_sources(root)
    kda, weights = parameters(root, outputs)
    cases = json.loads(_read_verified(Path("evals/m2/f09d_v10_inputs.json"), INPUT, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    common = None
    for case, sha in sorted(cases.items()):
        result = scene(outputs / "m2f09/v10", case, sha, kda, weights)
        if common is None:
            common = result
        require(common == result, case)
        print(case, "ok", flush=True)
    rows, targets = common
    groups = summarize(rows)
    unknown = {f: sum(row[f] is None for row in rows) for f in FIELDS}
    require(list(unknown.values()) == [1369, 1324, 1462], "v10 precision totals")
    report = dict(
        scope="F09-D",
        product_updated=False,
        execution_verified=False,
        inputs=cases,
        f01_sha256=CHAIN,
        sources=refs,
        contractions=len(rows),
        families=len(groups),
        unknown=unknown,
        conditional_projection_outputs=len(targets),
        additional_logical_traffic_B=0,
        conditional_library_request=dict(
            cublas="CUDA_R_32F",
            cublaslt="CUBLAS_COMPUTE_32F",
            operands="BF16",
            result="BF16",
            backend_selected=None,
            reduction_policy=None,
            premises="native CUDA mm, ordinary non-tunable BLAS path, successful call",
        ),
        global_peak_B=None,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    )
    for name, table in (("contractions", rows), ("families", groups), ("projections", targets)):
        with (out / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    audit(args.outputs, args.output_dir)
