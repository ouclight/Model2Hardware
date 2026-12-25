"""F09-M: independently reconstruct AttnRes and SiTU boundaries on pinned v19 IR."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evals.m2.audit_f09_expert_workspace import verify
from evals.m2.audit_f09_ffn import charge
from evals.m2.audit_f09_merge import HISTORY, PHASE
from model2hardware.attnres_access import evidence as attn_sources
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.moe_activation import evidence as moe_sources
from model2hardware.runtime_profile import ExpertDownProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

INPUTS = "51184192b3bf3fb6e8a9855db93b135b9d8c6ab23c1512bbe1fbd2d4d10a44e9"
CUDA = "27ba079b069fab4fa633b0ed23aad7fee6428c2a31330013dc98a1e2a6ef1e08"
ACCESS = "docs/M2_F07_INTEGRATION_SPEC.md#31-条件增量"
WEIGHT = "docs/M2_F05_INTEGRATION_SPEC.md#4-每步逻辑读取"
UNKNOWN = "docs/M2_MODEL_ANALYSIS_SPEC.md#M2-C-首批资源核算规格/F-C-TRAFFIC-1"
V = 7168 * 2


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-M mismatch: {label}")


def sources(outputs):
    root = Path("sources")
    refs = verify(root, outputs)
    refs["attnres"] = attn_sources(root)
    refs["moe"] = moe_sources(root)
    refs["runtime_commit"] = RUNTIME_COMMIT
    refs["csrc/activation_kernels.cu"] = CUDA
    path = root / "runtimes/vllm" / RUNTIME_COMMIT
    act = _read_verified(path / "csrc/activation_kernels.cu", CUDA, 1024**2).decode()
    kernel = act.split("void situ_and_mul_kernel(", 1)[1].split("\n}", 1)[0]
    require(
        "up_ptr = gate_ptr + d" in kernel
        and kernel.count("out_ptr[idx] =") == 1
        and "out_ptr[idx] = (scalar_t)situ_activation(g, u," in kernel
        and "situ_and_mul_kernel<scalar_t><<<" in act,
        "SiTU store",
    )
    triton = (path / "vllm/models/kimi_k3/nvidia/ops/attn_res.py").read_text()
    require(
        [x.split("+")[0].strip() for x in triton.split("tl.store(")[1:]]
        == ["prefix_ptr", "blocks_ptr", "output_ptr"],
        "Triton stores",
    )
    native = (path / "csrc/kimi_k3/attn_res_kernel.cu").read_text()
    for token in (
        "layer_res + (long long)tb * H",
        "write_idx * block_stride_r",
        "out_ptr + h_base",
    ):
        require(token in native, token)
    return refs


def norm(add, site, x, shape):
    def op(name, kind, args, dims=shape):
        return add(site + "." + name, kind, args, dims)

    reduced = shape[:-1] + [1]
    cast = op("cast", "cast", [x])
    square = op("square", "multiply", [cast])
    mean = op("reduce", "reduce_mean", [square], reduced)
    eps = op("epsilon", "add_scalar", [mean], reduced)
    inv = op("rsqrt", "rsqrt", [eps], reduced)
    y = op("normalize", "multiply", [cast, inv])
    return op("affine", "multiply", [y, site + ".weight"])


def attn_path(add, p, blocks, prefix, final):
    row = [1, 1, 7168]
    if blocks:
        count = len(blocks) + 1
        full = [1, 1, count, 7168]
        score = [1, 1, count]
        values = add(p + "sources", "stack", [*blocks, prefix], full)
        fp = add(p + "values_float", "cast", [values], full)
        z = norm(add, p + "score_norm", fp, full)
        product = add(p + "score_product", "multiply", [z, p + "score_weight"], full)
        scores = add(p + "scores", "reduce_sum", [product], score)
        mx = add(p + "softmax.max", "reduce_max", [scores], [1, 1, 1])
        shift = add(p + "softmax.shift", "subtract", [scores, mx], score)
        exp = add(p + "softmax.exp", "exp", [shift], score)
        total = add(p + "softmax.sum", "reduce_sum", [exp], [1, 1, 1])
        prob = add(p + "softmax.divide", "divide", [exp, total], score)
        view = add(p + "weights_view", "reshape", [prob], score + [1], "view")
        weighted = add(p + "weighted_values", "multiply", [fp, view], full)
        mix = add(p + "mix", "reduce_sum", [weighted], row)
    else:
        mix = add(p + "prefix_only", "identity", [prefix], row, "view")
    y = mix if final else norm(add, p + "output_norm", mix, row)
    return add(p + "cast_back", "cast", [y], row, "output")


def situ_path(add, b, shape):
    def op(name, kind, *args):
        return add(b + "situ." + name, kind, list(args), shape)

    g = op("gate_float", "cast", b + "gate_proj.out")
    u = op("up_float", "cast", b + "up_proj.out")

    def clip(name, x):
        scaled = op(name + "_scale_in", "scale", x)
        return op(name + "_scale_out", "scale", op(name + "_tanh", "tanh", scaled))

    gate = op("gate_mul", "multiply", clip("gate", g), op("gate_sigmoid", "sigmoid", g))
    result = op("multiply", "multiply", gate, clip("up", u))
    return add(b + "situ.cast_back", "cast", [result], shape, "output")


def manifest():
    leaves = {}
    regions = []
    users = defaultdict(set)
    blocks = []
    prefix = backing = PHASE + ".embedding.lookup.out"

    def add(key, operator, args, shape, role="internal"):
        require(key not in leaves, key)
        for tid in args:
            users[tid].add(key)
        weights = [tid for tid in args if tid.endswith((".weight", ".score_weight"))]
        leaves[key] = dict(
            owner=owner,
            operator=operator,
            args=args,
            shape=shape,
            role=role,
            weight_B=V * len(weights),
        )
        return key + ".out"

    row = [1, 1, 7168]
    for step in range(187):
        i, ffn = divmod(step, 2)
        final = step == 186
        layer = f"{PHASE}.layer.{i:03d}."
        p = (
            PHASE + ".final_attnres."
            if final
            else layer + ("pre_ffn." if ffn else "pre_attention.")
        )
        owner = p + "cast_back"
        reset = ffn and i % 12 == 0
        save = not final and not ffn and i % 12 == 0
        delta = None
        if reset:
            backing = layer + "attention.o_proj.out"
            prefix = add(
                layer + "attention_prefix.reset",
                "identity",
                [layer + "attention.o_proj.out"],
                row,
                "reset_alias",
            )
        elif step:
            prev = f"{PHASE}.layer.{i - 1:03d}."
            delta = (
                layer + "attention.o_proj.out"
                if ffn
                else prev + ("ffn.down_proj.out" if i == 1 else "ffn.merge.out")
            )
            prefix = add(
                layer + "attention_prefix.add" if ffn else prev + "residual.add",
                "add" if ffn else "elementwise_add",
                [prefix, delta],
                row,
                "inplace_update",
            )
        out = attn_path(add, p, blocks, prefix, final)
        if final:
            targets = [PHASE + ".output.final_norm." + n for n in ("square", "normalize")]
        elif ffn:
            targets = [
                layer + "ffn." + n
                for n in (
                    ("router.projection", "routed_down_proj", "shared.gate_proj", "shared.up_proj")
                    if i
                    else ("gate_proj", "up_proj")
                )
            ]
        else:
            targets = [
                layer + "attention." + n
                for n in (
                    ("q_a_proj", "kv_a_proj", "g_proj")
                    if i % 4 == 3 or i == 92
                    else ("q_proj", "k_proj", "v_proj", "f_a_proj", "b_proj", "g_proj")
                )
            ]
        users[out].update(targets)
        regions.append(
            dict(
                owner=owner,
                family="attnres",
                read_B=V * (1 + len(blocks) + bool(delta)),
                write_B=V * (1 + bool(delta) + save),
                output_B=V,
                backing=backing,
                blocks=len(blocks),
                delta=delta,
                save_slot=len(blocks) if save else None,
                reset=bool(reset),
            )
        )
        if save:
            blocks.append(
                add(layer + "block_write.copy", "block_write", [prefix], row, "block_save")
            )

    for i in range(93):
        for family, n, width in (
            [("shared", 1, 6144), ("selected_experts", 16, 3072)] if i else [("dense", 1, 33792)]
        ):
            b = f"{PHASE}.layer.{i:03d}.ffn." + ("" if not i else family + ".")
            owner = b + "situ.cast_back"
            out = situ_path(add, b, [1, 1, width] if n == 1 else [1, 1, n, width])
            users[out].add(b + "down_proj")
            size = 2 * n * width
            regions.append(
                dict(
                    owner=owner,
                    family=family,
                    read_B=2 * size,
                    write_B=size,
                    output_B=size,
                    backing=b + "gate_up_proj.out.storage",
                    blocks=None,
                    delta=None,
                    save_slot=None,
                    reset=False,
                )
            )
    return leaves, users, regions


def check_leaf(key, spec, t, users, args, op, metrics, region):
    tid = key + ".out"
    require(
        t["producer"] == key
        and t["id"] == tid
        and op == spec["operator"]
        and t["shape"]["value"] == spec["shape"]
        and sorted(t["consumers"]) == sorted(users[tid])
        and args == set(spec["args"]),
        key,
    )
    output = spec["role"] == "output"
    require(
        t["storage_dtype"]["value"]
        == ("BF16" if key == PHASE + ".final_attnres.cast_back" else None)
        and t["stored_shape"]["value"] is None,
        key,
    )
    for direction in ("read", "write"):
        field = "logical_" + direction
        amount = (
            region[direction + "_B"]
            if output
            else (spec["weight_B"] or None)
            if direction == "read"
            else None
        )
        charge(metrics, key, field, amount)
        require(
            metrics[key, field]["formula_ref"]
            == (ACCESS if output else WEIGHT if amount else UNKNOWN),
            key + " " + field,
        )


def check_situ(b, region, ts, aliases, metrics):
    size = region["output_B"]
    selected = region["family"] == "selected_experts"
    rows = 16 if selected else 1
    width = size // (2 * rows)
    sid = b + "gate_up_proj.out.storage"
    require(aliases[sid] == {b + "gate_proj.out", b + "up_proj.out"}, sid)
    for part in ("gate", "up"):
        t = ts[b + part + "_proj.out"]
        require(
            t["storage_dtype"]["value"] == "BF16"
            and t["stored_shape"]["value"] == [rows, width]
            and t["consumers"] == [b + "situ." + part + "_float"],
            b + part,
        )
    charge(metrics, b + "gate_proj", "logical_write", size * 2)
    charge(metrics, b + "up_proj", "logical_write", None)
    charge(metrics, b + "down_proj", "logical_read", size + (0 if selected else width * V))


def inspect(data):
    leaves, users, regions = manifest()
    by_owner = {r["owner"]: r for r in regions}
    ir = data["ir"]
    ts = {t["id"]: t for t in ir["tensors"]}
    nodes = {n["id"]: n["operator"] for n in ir["nodes"] if n["kind"] == "operator"}
    relevant = {
        k
        for k in nodes
        if k.startswith(PHASE + ".final_attnres.")
        or (
            k.startswith(PHASE + ".layer.")
            and (
                k.removeprefix(PHASE + ".").split(".")[2]
                in {"pre_ffn", "pre_attention", "attention_prefix", "residual", "block_write"}
                or ".ffn." in k
                and ".situ." in k
            )
        )
    }
    require(relevant == leaves.keys(), str(sorted(relevant ^ leaves.keys())[:3]))
    aliases = defaultdict(set)
    inputs = defaultdict(set)
    for t in ts.values():
        aliases[t["storage_id"]].add(t["id"])
        for user in t["consumers"]:
            inputs[user].add(t["id"])
    metrics = {(m["node_id"], m["name"]): m["metric"] for m in data["analysis"]["metrics"]}
    for r in regions:
        if r["family"] != "attnres":
            check_situ(r["owner"].removesuffix("situ.cast_back"), r, ts, aliases, metrics)
    records = []
    for k, spec in leaves.items():
        t = ts[k + ".out"]
        r = by_owner[spec["owner"]]
        check_leaf(k, spec, t, users, inputs[k], nodes[k], metrics, r)
        sid = t["storage_id"]
        expected_sid = (
            spec["args"][0] + ".storage" if k.endswith(".weights_view") else t["id"] + ".storage"
        )
        require(sid == expected_sid, k)
        if k.endswith(".weights_view"):
            require(aliases[sid] == {t["id"], spec["args"][0]}, k)
        elif k.endswith(".softmax.divide"):
            require(
                aliases[sid] == {t["id"], k.removesuffix("softmax.divide") + "weights_view.out"}, k
            )
        else:
            require(aliases[sid] == {t["id"]}, k)
        records.append(
            dict(
                node=k,
                family=r["family"],
                owner=r["owner"],
                role=spec["role"],
                weight_read_B=spec["weight_B"],
                storage=sid,
                inputs=json.dumps(spec["args"], separators=(",", ":")),
                consumers=json.dumps(sorted(users[t["id"]]), separators=(",", ":")),
                activation_read_B=r["read_B"] if spec["role"] == "output" else None,
                activation_write_B=r["write_B"] if spec["role"] == "output" else None,
            )
        )
    return regions, records


def scene(args):
    root, mode, name, sha = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_down_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, ExpertDownProfile)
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
                "expert_down_case": "k3_marlin_weighted_direct_v1",
                "moe_backend": "marlin",
                "activation_case": "k3_f01_eager_marlin_v1",
                "routing_case": "k3_cuda_fused_single_group_v1",
            }.items()
        )
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-31-expert-down"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data)


def summarize(regions, records):
    require(
        len(regions) == len({r["owner"] for r in regions}) == 372
        and len(records) == len({r["node"] for r in records}) == 7438,
        "coverage",
    )
    totals = {}
    for family in ("attnres", "dense", "shared", "selected_experts"):
        calls = [r for r in regions if r["family"] == family]
        leaves = [r for r in records if r["family"] == family]
        totals[family] = dict(
            calls=len(calls),
            leaves=len(leaves),
            activation_read_B=sum(r["read_B"] for r in calls),
            activation_write_B=sum(r["write_B"] for r in calls),
            weight_read_B=sum(r["weight_read_B"] for r in leaves),
            roles=Counter(r["role"] for r in leaves),
        )
    require(
        totals["attnres"]["activation_read_B"] == 16930816
        and totals["attnres"]["activation_write_B"] == 5347328
        and totals["attnres"]["weight_read_B"] == 7999488,
        "AttnRes totals",
    )
    return totals


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09m_v19_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    refs = sources(outputs)
    args = [(outputs / "m2f09/v19", *case.split("-"), sha) for case, sha in cases.items()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = pool.map(scene, args)
        regions, records = next(results)
        for name, result in zip(list(cases)[1:], results, strict=True):
            require(result == (regions, records), name)
    summary = dict(
        scope="F09-M",
        inputs=cases,
        sources=refs,
        totals=summarize(regions, records),
        product_updated=False,
        execution_verified=False,
        additional_boundary_B=0,
        global_peak_B=None,
        physical_traffic_B=None,
        internal_reload_B=None,
        first_native_score_read_B=None,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("regions", regions), ("leaves", records)]:
        with (out / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    print(json.dumps(summary["totals"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    audit(args.outputs, args.output_dir, args.jobs)
