"""F09-O: compare source-level precision evidence and v20 contract MACs, offline."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evals.m2.audit_f09_contractions import FIELDS
from evals.m2.audit_f09_expert_down import SOURCES as MARLIN
from evals.m2.audit_f09_expert_down import source_sites
from evals.m2.audit_f09_kda_recurrence import kernel_sites
from evals.m2.audit_f09_lifetime import MLA, MODES, PINS, pinned
from evals.m2.audit_f09_merge import HISTORY, PHASE
from evals.m2.audit_f09_mla_bmm import verify
from model2hardware.kda_activation import evidence as kda_sources
from model2hardware.linear_path_sources import output_dependencies
from model2hardware.snapshots import RUNTIME_RECURRENCE, load_kimi3_sources
from model2hardware.source_ids import RUNTIME_COMMIT

GATE = "vllm/model_executor/layers/fused_moe/router/gate_linear.py"
ATTN = "vllm/v1/attention/ops/triton_decode_attention.py"
FILES = {
    GATE: "18583f5a25cb2c64fc6708923ec0bf601815629fc7f72659ab2d50ecfc891575",
    ATTN: "c7915ed5afb74e3c56d877791a86850985149dddf37384da6146bfc4eb46f479",
}
# Separate interface facts from the product's compute and accumulation fields.
PATHS = {
    "linear": ("matmul", "BF16", "FP32 BLAS request if ordinary mm", "F09-D/E/F/H, F04-C"),
    "mla_split": ("matmul", "BF16", "CuTe or DSV3 or mm fallback; no selected kernel", "F09-H"),
    "router": ("matmul", "BF16", "FP32 result; specialized or mixed output mm", "GateLinear"),
    "bmm": ("batched_matmul", "BF16", "FP32 BLAS request if ordinary bgemm", "F09-I"),
    "qk": ("batched_matmul", "BF16", "two tl.dot calls per tile; no full scores", "F09-J"),
    "pv": ("batched_matmul", "BF16", "local probabilities cast to V; FP32 outer sum", "F09-J"),
    "state": ("state_matvec", "FP32", "FP32 expression; tl.sum lowering unverified", "F09-K"),
    "marlin": (
        "expert_batched_matmul",
        "BF16",
        "FP32 MMA after W4 decode; not final merge",
        "F08-B/F09-L",
    ),
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-O mismatch: {label}")


def sources(outputs):
    root = Path("sources")
    refs = verify(root, outputs)
    v = root / "runtimes/vllm" / RUNTIME_COMMIT
    refs["marlin"] = source_sites(*(pinned(v / p, d).decode() for p, d in MARLIN.items()))
    refs["triton_reference"] = output_dependencies(root)
    sha = next(r["sha256"] for r in kda_sources(root) if r["path"] == RUNTIME_RECURRENCE)
    refs["packed_sites"] = kernel_sites(pinned(v / RUNTIME_RECURRENCE, sha))
    refs["source_hashes"] = {**FILES, **MARLIN, RUNTIME_RECURRENCE: sha}
    gate = pinned(v / GATE, FILES[GATE]).decode()
    require(
        "ll_bf16_gemm(x, self.weight)" in gate
        and "torch.mm(x, self.weight.T, out_dtype=torch.float32)" in gate,
        GATE,
    )
    grouped = "\n".join(pinned(v / ATTN, FILES[ATTN]).decode().splitlines()[324:479])
    require(
        grouped.count("tl.dot(") == 3
        and "acc += tl.dot(p.to(v.dtype), v)" in grouped
        and "acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)" in grouped,
        ATTN,
    )
    cp = load_kimi3_sources(root).checkpoint
    weights = {"language_model.lm_head.weight": (163840, 7168)}
    for i in range(1, 93):
        weights[f"language_model.model.layers.{i}.block_sparse_moe.gate.weight"] = (896, 7168)
    for name, shape in weights.items():
        w = cp.entries[name]
        require(
            w.shape == shape and w.dtype == "BF16" and w.nbytes == shape[0] * shape[1] * 2, name
        )
    refs["head_router_headers"] = {key: cp.files[cp.entries[key].header].sha256 for key in weights}
    return refs


def schedule(history):
    # Logical contraction extents, including all selected slots, never the entire expert bank.
    require(type(history) is int and history >= 0, "history")
    h = 7168
    result = {}

    def add(base, family, role, macs, path="linear"):
        key = base + "." + role
        require(key not in result, key)
        result[key] = (family + "." + role, macs, path)

    for i in range(93):
        layer = f"{PHASE}.layer.{i:03d}"
        a = layer + ".attention"
        if i in MLA:
            for name, n in [("q_a_proj", 1536), ("kv_a_proj", 576)]:
                add(a, "MLA", name, h * n, "mla_split")
            add(a, "MLA", "q_b_proj", 1536 * 18432)
            for role in ("o_proj", "g_proj"):
                add(a, "MLA", role, h * 12288)
            for role in ("q_absorb", "v_expand"):
                add(a, "MLA", role, 96 * 128 * 512, "bmm")
            for role, width in [("qk", 576), ("pv", 512)]:
                add(a, "MLA", role, 96 * (history + 1) * width, role)
        else:
            for name in "qkvgo":
                add(a, "KDA", name + "_proj", h * 12288)
            add(a, "KDA", "f_a_proj", h * 128)
            add(a, "KDA", "f_b_proj", 128 * 12288)
            add(a, "KDA", "b_proj", h * 96)
            for name in ("prediction", "readout"):
                add(a, "KDA", "recurrence." + name, 96 * 128 * 128, "state")
        f = layer + ".ffn"
        for name in ("gate_proj", "up_proj", "down_proj"):
            if not i:
                add(f, "dense", name, h * 33792)
            else:
                add(f, "MoE", "shared." + name, h * 6144)
                add(f, "MoE", "selected_experts." + name, 16 * 3072 * 3584, "marlin")
        if i:
            add(f, "MoE", "router.projection", h * 896, "router")
            for role in ("routed_down_proj", "routed_up_proj"):
                add(f, "MoE", role, h * 3584)
    add(PHASE + ".lm_head", "lm_head", "projection", h * 163840)
    return result


def precision(family, path):
    storage = "BF16"
    if path in {"state", "qk"} or family == "MoE.selected_experts.down_proj":
        storage = None
    elif path == "router":
        storage = "FP32"
    compute = {"marlin": "BF16", "state": "FP32"}.get(path)
    return storage, compute, "FP32" if path == "marlin" else None


def check(key, spec, node, tensor, mac, flop):
    family, count, path = spec
    op, operand, condition, evidence = PATHS[path]
    require(
        node["operator"] == op and node["support"] == "represented" and tensor["producer"] == key,
        key,
    )
    actual = tuple(tensor[f]["value"] for f in FIELDS)
    require(actual == precision(family, path), key + " precision")
    for m, value in [(mac, count), (flop, 2 * count)]:
        require(
            m["status"] == "known"
            and m["value"] == value
            and m["formula_ref"].endswith("/F-C-CONTRACT-1"),
            key + " arithmetic",
        )
    return dict(
        node=key,
        family=family,
        path=path,
        operator=op,
        macs=count,
        **dict(zip(FIELDS, actual, strict=True)),
        conditional_operand=operand,
        condition=condition,
        evidence=evidence,
    )


def inspect(args):
    root, mode, name, digest = args
    history = HISTORY[name]
    a = json.loads(pinned(root / mode / name / "kimi3_decode.json", digest))
    s = a["scenario"]
    require(
        s["analysis_plan"].endswith(f".fusion_{mode}_v20")
        and s["history_tokens"] == history
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and a["analysis"]["formula_version"] == "m2-resource-32-fusion",
        name,
    )
    plan = schedule(history)
    nodes = {n["id"]: n for n in a["ir"]["nodes"]}
    tensors = {t["id"]: t for t in a["ir"]["tensors"]}
    metrics = {(m["node_id"], m["name"]): m["metric"] for m in a["analysis"]["metrics"]}
    ops = {r[0] for r in PATHS.values()}
    require(
        plan.keys()
        == {k for k, n in nodes.items() if n["operator"] in ops}
        == {
            k
            for (k, f), m in metrics.items()
            if f == "macs" and (m["formula_ref"] or "").endswith("/F-C-CONTRACT-1")
        },
        "coverage",
    )
    rows = [
        check(k, plan[k], nodes[k], tensors[k + ".out"], metrics[k, "macs"], metrics[k, "flops"])
        for k in sorted(plan)
    ]
    total = sum(r["macs"] for r in rows)
    root_mac = metrics[s["id"], "macs"]
    require(root_mac["status"] == "known" and total == root_mac["value"], "root")
    return rows


def summarize(rows):
    counts = Counter(r["path"] for r in rows)
    require(
        counts
        == dict(linear=1088, mla_split=48, router=92, bmm=48, qk=24, pv=24, state=138, marlin=276),
        "path totals",
    )
    require(len({r["family"] for r in rows}) == 32, "families")
    result = {
        "macs": sum(r["macs"] for r in rows),
        "by_path": {
            p: dict(nodes=n, macs=sum(r["macs"] for r in rows if r["path"] == p))
            for p, n in counts.items()
        },
    }
    for field, expected in zip(FIELDS, [254, 1324, 1462], strict=True):
        missing = [r for r in rows if r[field] is None]
        require(len(missing) == expected, field)
        result[field] = dict(unknown=len(missing), unknown_macs=sum(r["macs"] for r in missing))
    return result


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(outputs, out, jobs):
    pins = json.loads(pinned(Path(__file__).with_name("f09n_v20_inputs.json"), PINS))
    tasks = [(outputs / "m2f09/v20", m, n, pins[m + "-" + n]) for m in MODES for n in HISTORY]
    refs = sources(outputs)
    scenes = {}
    common = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (_, mode, name, digest), rows in zip(tasks, pool.map(inspect, tasks), strict=True):
            history = HISTORY[name]
            require(rows == common.setdefault(history, rows), "rate or mode drift")
            scenes[mode + "-" + name] = dict(history=history, sha256=digest, **summarize(rows))
    base = common[4096]
    groups = []
    for history, rows in sorted(common.items()):
        by_family = Counter(r["family"] for r in rows)
        for family, count in sorted(by_family.items()):
            items = [r for r in rows if r["family"] == family]
            groups.append(
                dict(
                    history=history,
                    family=family,
                    path=items[0]["path"],
                    nodes=count,
                    macs=sum(r["macs"] for r in items),
                )
            )
        for row, b in zip(rows, base, strict=True):
            delta = {"qk": 576, "pv": 512}.get(row["path"], 0) * 96 * (history - 4096)
            require(row == b | {"macs": b["macs"] + delta}, row["node"])
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "baseline.csv", base)
    write_csv(out / "families.csv", groups)
    summary = dict(
        scope="F09-O",
        source_evidence=refs,
        scenarios=scenes,
        runtime_selected=False,
        product_changes=False,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    audit(args.outputs, args.output_dir, args.jobs)
