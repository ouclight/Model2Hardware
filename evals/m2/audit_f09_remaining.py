"""F09-F: classify pinned v12 contraction gaps without changing product data."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from evals.m2.audit_f09_contractions import FIELDS, family
from evals.m2.audit_f09_ffn import charge
from evals.m2.audit_f09_ffn import evidence as ffn_evidence
from evals.m2.audit_f09_merge import CHAIN, HISTORY, PHASE, proof
from model2hardware.activation_analysis import trace_prefix
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.kimi3 import _layer_kinds
from model2hardware.linear_path_sources import expert_compute_sources
from model2hardware.runtime_profile import FFNProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified, load_kimi3_sources

INPUTS = "37372434619959b1e7dfd0098385a28726f436000490fb45139d81247f16ea72"
PACKED = {
    "q_proj": 12288,
    "k_proj": 12288,
    "v_proj": 12288,
    "g_proj": 12288,
    "f_a_proj": 128,
    "b_proj": 96,
}
LINEAR = {
    **{r: (7168, n) for r, n in PACKED.items()},
    "f_b_proj": (128, 12288),
    "o_proj": (12288, 7168),
}
OPS = {"matmul", "batched_matmul", "expert_batched_matmul", "state_matvec"}
EXPECTED = {
    "kda_packed": 138,
    "kda_linear": 138,
    "expert_strided": 184,
    "expert_fused_down": 92,
    "kda_internal": 138,
    "mla_linear": 120,
    "mla_bmm": 48,
    "mla_attention": 48,
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-F mismatch: {label}")


def classify(name, op):
    group, role = name.split(".", 1)
    if group == "KDA":
        if role in ("recurrence.prediction", "recurrence.readout") and op == "state_matvec":
            return "kda_internal"
        if op == "matmul" and role in ("f_a_proj", "b_proj", "f_b_proj", "o_proj"):
            return "kda_packed" if role in PACKED else "kda_linear"
    if group == "MoE" and op == "expert_batched_matmul":
        if role in ("selected_experts.gate_proj", "selected_experts.up_proj"):
            return "expert_strided"
        if role == "selected_experts.down_proj":
            return "expert_fused_down"
    if group == "MLA":
        if op == "matmul" and role in ("q_a_proj", "kv_a_proj", "q_b_proj", "g_proj", "o_proj"):
            return "mla_linear"
        if op == "batched_matmul" and role in ("q_absorb", "v_expand", "qk", "pv"):
            return "mla_attention" if role in ("qk", "pv") else "mla_bmm"
    raise ValueError("unclassified contraction: " + name)


def evidence(root, outputs):
    refs = ffn_evidence(root)
    expert_compute_sources(root)
    model = load_kimi3_sources(root)
    cfg = model.text_config
    table = json.loads(_read_verified(outputs / "m2f01/table/verified/chain.json", CHAIN, 1024**2))
    require(len(table["layers"]) == 92 and table["backend_selected"] is None, "F01")
    for i, row in enumerate(table["layers"], 1):
        proof(row, i)
    kinds = [kind for kind, _ in _layer_kinds(cfg)]
    kda = {i for i, v in enumerate(kinds) if v == "KDA"}
    require(
        len(kinds) == 93
        and len(kda) == 69
        and cfg["num_experts_per_token"] == 16
        and cfg["hidden_act"] == "situ"
        and cfg["activation_situ_beta"] == 4
        and cfg["activation_situ_linear_beta"] == 25
        and cfg["moe_intermediate_size"] == 3072
        and cfg["routed_expert_hidden_size"] == 3584
        and cfg["hidden_size"] == 7168
        and "re:.*self_attn.*" in cfg["quantization_config"]["ignore"]
        and cfg["linear_attn_config"]["num_heads"] == 96
        and cfg["linear_attn_config"]["head_dim"] == 128,
        "configuration",
    )
    require(
        not {(49376, 7168), (12288, 128), (7168, 12288)}.intersection(
            map(tuple, refs["skinny_shapes"])
        ),
        "KDA GEMM",
    )
    prefix = trace_prefix(
        kinds, cfg["attn_res_block_size"], seed_dtype="BF16", linear_preserves=True
    )
    cp = model.checkpoint
    for i in sorted(kda):
        require(
            prefix[i]["attention_output_dtype"] == "BF16"
            and prefix[i]["kda_boundary"]["qkv_projection_dtype"] == "BF16",
            i,
        )
        for role, (k, n) in LINEAR.items():
            base = f"language_model.model.layers.{i}.self_attn.{role}"
            w = cp.entries[base + ".weight"]
            require(
                w.name == base + ".weight"
                and w.header in cp.files
                and w.dtype == "BF16"
                and w.shape == (n, k)
                and w.nbytes == 2 * n * k
                and not any(
                    base + x in cp.entries for x in (".bias", ".weight_scale", ".weight_packed")
                ),
                base,
            )
    return kda, refs


def layout(role):
    # All offsets and strides refer to bytes, relative to the start of the active row block.
    if role in LINEAR:
        n = LINEAR[role][1]
        offset = 0
        if role in PACKED:
            for name, width in PACKED.items():
                if name == role:
                    break
                offset += 2 * width
        return (
            "in_proj_qkvgfab" if role in PACKED else role,
            1,
            offset,
            2 * n,
            2 * sum(PACKED.values()) if role in PACKED else 2 * n,
        )
    require(role in ("selected_experts.gate_proj", "selected_experts.up_proj"), role)
    return ("workspace2.gemm1", 16, 6144 if role.endswith(".up_proj") else 0, 6144, 12288)


def partition(roles, rows, stride):
    spans = []
    owners = set()
    for role in roles:
        owner, count, offset, size, step = layout(role)
        owners.add(owner)
        require((count, step) == (rows, stride) and offset + size <= stride, role)
        spans.extend((i * step + offset, i * step + offset + size) for i in range(count))
    cursor = 0
    for start, end in sorted(spans):
        require(start == cursor and end > start, "partition")
        cursor = end
    require(len(owners) == 1 and cursor == rows * stride, "coverage")
    return cursor


def check_kda(layer, tensors, inputs, aliases, metrics):
    base = layer + ".attention."
    for role, (k, n) in LINEAR.items():
        key = base + role
        x = (
            layer + ".pre_attention.cast_back.out"
            if role in PACKED
            else base + ("f_a_proj.out" if role == "f_b_proj" else "flatten.out")
        )
        w = tensors[key + ".weight"]
        t = tensors[key + ".out"]
        peers = {t["id"]}
        if role in ("g_proj", "f_b_proj"):
            peers.add(base + ("gate_heads.out" if role == "f_b_proj" else "output_gate_heads.out"))
        require(
            inputs[key] == {x, w["id"]}
            and tensors[x]["shape"]["value"] == [1, 1, k]
            and w["shape"]["value"] == [k, n]
            and w["stored_shape"]["value"] == [n, k]
            and w["storage_dtype"]["value"] == "BF16"
            and w["role"] == "weight"
            and t["shape"]["value"] == [1, 1, n]
            and aliases[t["storage_id"]] == peers
            and t["storage_dtype"]["value"]
            == ("BF16" if role in ("q_proj", "k_proj", "v_proj", "g_proj") else None)
            and t["stored_shape"]["value"] is None,
            key,
        )
        charge(metrics, key, "macs", k * n)
        charge(
            metrics,
            key,
            "logical_read",
            2 * k * n + (2 * k if role == "q_proj" or role not in PACKED else 0),
        )
        charge(
            metrics,
            key,
            "logical_write",
            98752 if role == "q_proj" else None if role in PACKED else 2 * n,
        )
    for role, user in [
        ("f_a_proj", "f_b_proj"),
        ("b_proj", "recurrence.beta_sigmoid"),
        ("f_b_proj", "gate_heads"),
    ]:
        require(tensors[base + role + ".out"]["consumers"] == [base + user], role)


def check_experts(base, tensors, inputs, metrics):
    for role in ("gate", "up", "down"):
        key = base + role + "_proj"
        down = role == "down"
        src = base + ("situ.cast_back.out" if down else "dispatch.out")
        user = base + ("weighted" if down else "situ." + role + "_float")
        t = tensors[key + ".out"]
        require(
            inputs[key] == {src, base + role + "_format.out"}
            and t["consumers"] == [user]
            and t["shape"]["value"] == [1, 1, 16, 3584 if down else 3072]
            and [t[f]["value"] for f in FIELDS] == [None, "BF16", "FP32"],
            key,
        )
        charge(metrics, key, "macs", 16 * 3072 * 3584)
    require(
        inputs[base + "weighted"] == {base + "down_proj.out", base + "weight_view.out"}
        and tensors[base + "weighted.out"]["consumers"] == [base + "combine"],
        base,
    )
    for role, r, w in (
        ("gate_proj", 7168, 196608),
        ("up_proj", None, None),
        ("situ.cast_back", 196608, 98304),
        ("down_proj", 98304, 114688),
        ("weighted", None, None),
        ("combine", 114688, 7168),
    ):
        charge(metrics, base + role, "logical_read", r)
        charge(metrics, base + role, "logical_write", w)


def inspect(data, kda):
    ir = data["ir"]
    nodes = {n["id"]: n["operator"] for n in ir["nodes"] if n["operator"] in OPS}
    ts = {t["id"]: t for t in ir["tensors"]}
    stores = {s["id"]: s for s in ir["storages"]}
    inputs = defaultdict(set)
    aliases = defaultdict(set)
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
    require(len(keys) == 1738 and keys == nodes.keys(), "contract set")
    for i in range(93):
        layer = f"{PHASE}.layer.{i:03d}"
        if i in kda:
            check_kda(layer, ts, inputs, aliases, metrics)
        if i:
            check_experts(layer + ".ffn.selected_experts.", ts, inputs, metrics)
    rows = []
    missing = Counter()
    for key in sorted(keys):
        t = ts[key + ".out"]
        missing.update(f for f in FIELDS if t[f]["value"] is None)
        if t["storage_dtype"]["value"] is not None:
            continue
        name = family(key, kda)
        group = classify(name, nodes[key])
        sid = t["storage_id"]
        require(
            t["producer"] == key
            and t["stored_shape"]["value"] is None
            and stores[sid]["capacity"]["status"] == "unknown",
            key,
        )
        if group.startswith("expert_"):
            require(aliases[sid] == {t["id"]} and sid == t["id"] + ".storage", sid)
        if group.startswith("kda_") and group != "kda_internal":
            require(
                t["compute_dtype"]["value"] is None and t["accumulation_dtype"]["value"] is None,
                key,
            )
        candidate = group in ("kda_packed", "kda_linear", "expert_strided")
        owner, count, offset, size, stride = (
            layout(name.split(".", 1)[1]) if candidate else (None,) * 5
        )
        rows.append(
            dict(
                node=key,
                layer=int(key.split(".layer.")[1][:3]),
                family=name,
                operator=nodes[key],
                group=group,
                storage=sid,
                aliases=json.dumps(sorted(aliases[sid])),
                compute=t["compute_dtype"]["value"],
                accumulation=t["accumulation_dtype"]["value"],
                conditional_dtype="BF16" if candidate else None,
                local_buffer=owner,
                rows=count,
                offset_B=offset,
                row_slice_B=size,
                stride_B=stride,
            )
        )
    require(
        [missing[f] for f in FIELDS] == [906, 1324, 1462]
        and Counter(r["group"] for r in rows) == EXPECTED,
        "coverage",
    )
    return rows


def scene(args):
    root, mode, name, sha, kda = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_ffn_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, FFNProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-24-ffn-storage"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data, kda)


def audit(outputs, out, jobs=1):
    from concurrent.futures import ProcessPoolExecutor

    cases = json.loads(_read_verified(Path("evals/m2/f09f_v12_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    kda, refs = evidence(Path("sources"), outputs)
    expert_sha = "dc6d82d820d8e608024d1bb8bb867c3c2f44c188ca4b779b53f05bdced9918f4"
    _read_verified(Path("evals/m2/expert_compute_sources.json"), expert_sha, 16384)
    args = [(outputs / "m2f09/v12", *case.split("-"), sha, kda) for case, sha in cases.items()]
    rows = None
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            if rows is None:
                rows = items
            require(rows == items, case)
            print(case, "ok", flush=True)
    counts = Counter((r["family"], r["operator"], r["group"], r["conditional_dtype"]) for r in rows)
    families = [
        dict(family=f, operator=o, group=g, conditional_dtype=d, outputs=c)
        for (f, o, g, d), c in sorted(counts.items())
    ]
    buffers = []
    for role in (*LINEAR, "selected_experts.gate_proj", "selected_experts.up_proj"):
        owner, count, offset, size, stride = layout(role)
        buffers.append(
            dict(
                role=role,
                local_buffer=owner,
                rows=count,
                offset_B=offset,
                row_slice_B=size,
                stride_B=stride,
            )
        )
    summary = dict(
        scope="F09-F",
        inputs=cases,
        sources=refs,
        expert_receipt=expert_sha,
        f01_sha256=CHAIN,
        execution_verified=False,
        product_updated=False,
        unknown_storage=len(rows),
        families=len(families),
        groups=EXPECTED,
        conditional_bf16=sum(r["conditional_dtype"] == "BF16" for r in rows),
        kda_packed_row_B=partition(PACKED, 1, 98752),
        expert_gemm1_active_B=partition(
            ["selected_experts.gate_proj", "selected_experts.up_proj"], 16, 12288
        ),
        global_peak_B=None,
        additional_logical_traffic_B=0,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("outputs", rows), ("families", families), ("layouts", buffers)]:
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
