"""F09-G: audit selected-expert views and reuse on pinned v13 Decode graphs."""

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
from evals.m2.audit_f09_remaining import OPS, check_experts, evidence, layout
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.expert_parameters import banks, inventory, verify_config
from model2hardware.linear_path_sources import marlin_native_sources, mla_memory_sources
from model2hardware.moe_activation import flow, workspace
from model2hardware.runtime_profile import KDAProjectionProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified, load_kimi3_sources
from model2hardware.weight_binding import weight_bindings

INPUTS = "c28be69789409dafafd525e2dad4834f7f6969735568c0547dd2d2fb5587eb37"
RECEIPTS = {
    "mla_memory_sources": "b3de16f5387d399a8c75c8d70bc39f6e6926152c5224a5ad0ea8273d7410b194",
    "marlin_native_sources": "4a9dd8e049daaf50b18be6df6ba391bce01488f26edc3d8ab7cfd6870321bb2f",
    "expert_compute_sources": "dc6d82d820d8e608024d1bb8bb867c3c2f44c188ca4b779b53f05bdced9918f4",
}
ROLES = ("gate", "up", "down")
W2 = 114688
END = 311296


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-G mismatch: {label}")


def verify(root, outputs):
    _, refs = evidence(root, outputs)
    for name, sha in RECEIPTS.items():
        _read_verified(Path(f"evals/m2/{name}.json"), sha, 16384)
    mla_memory_sources(root)
    marlin_native_sources(root)
    model = load_kimi3_sources(root)
    cfg = model.text_config
    verify_config(cfg)
    parts = inventory(weight_bindings(cfg, PHASE), model.checkpoint)
    checked = banks(PHASE, parts)
    require(len(checked) == 368, "expert banks")
    refs["expert_banks_and_scales"] = len(checked)
    refs["workspace_receipts"] = RECEIPTS
    return refs


def plan():
    """Offsets are relative to a single manager request, not physical addresses."""
    sizes = workspace(1, 16, 3072, 3584)
    first = max(sizes["workspace13_bytes"], sizes["separate_output_bytes"])
    second = sizes["workspace2_bytes"]
    aligned = [(v + 255) // 256 * 256 for v in (first, second)]
    require(aligned == [W2, 196608] and sum(aligned) == END, "aligned request")
    windows = []
    for name, area, start, stop in flow(True)["workspace_uses"]:
        size = sizes[area + "_views"][name]
        offset = 0 if area == "workspace13" else aligned[0]
        windows.append(
            dict(
                view=name,
                workspace=area,
                start_operation=start,
                stop_operation=stop,
                start_B=offset,
                end_B=offset + size,
            )
        )
    return windows


def rows():
    result = []
    for role in ("gate", "up"):
        _, count, start, size, stride = layout("selected_experts." + role + "_proj")
        for i in range(count):
            begin = start + i * stride
            result.append(
                dict(
                    role=role,
                    row=i,
                    local_start_B=begin,
                    local_end_B=begin + size,
                    manager_start_B=W2 + begin,
                    manager_end_B=W2 + begin + size,
                )
            )
    return sorted(result, key=lambda r: r["local_start_B"])


def check_layout(windows, spans):
    require(len(spans) == 32, "row count")
    for i, r in enumerate(spans):
        start = i * 6144
        require(
            (r["row"], r["role"]) == (i // 2, ("gate", "up")[i % 2])
            and (r["local_start_B"], r["local_end_B"]) == (start, start + 6144)
            and (r["manager_start_B"], r["manager_end_B"]) == (W2 + start, W2 + start + 6144),
            "Gate/Up order",
        )
    for i, a in enumerate(windows):
        for b in windows[:i]:
            overlap = max(a["start_B"], b["start_B"]) < min(a["end_B"], b["end_B"])
            live = max(a["start_operation"], b["start_operation"]) < min(
                a["stop_operation"], b["stop_operation"]
            )
            require(not (overlap and live), "simultaneous overlap")
    require(
        [
            (
                w["view"],
                w["workspace"],
                w["start_operation"],
                w["stop_operation"],
                w["start_B"],
                w["end_B"],
            )
            for w in windows
        ]
        == [
            ("gate_up", "workspace2", 0, 2, 114688, 311296),
            ("situ", "workspace13", 1, 3, 0, 98304),
            ("weighted_down", "workspace2", 2, 4, 114688, 229376),
        ],
        "workspace boundaries",
    )


def check_layer(layer, ts, stores, aliases, inputs, metrics, nodes):
    ffn = f"{PHASE}.layer.{layer:03d}.ffn."
    base = ffn + "selected_experts."
    check_experts(base, ts, inputs, metrics)
    ids = ffn + "router.topk.out"
    require(
        ts[ids]["shape"]["value"] == [1, 1, 16]
        and ts[ids]["storage_dtype"]["value"] == "INT32"
        and ts[ids]["producer"] == ffn + "router.topk"
        and nodes[ffn + "router.topk"] == "topk_indices"
        and ts[base + "weight_view.out"]["storage_dtype"]["value"] == "FP32",
        "routing",
    )
    proposed = base + "gate_up_proj.out.storage"
    require(proposed not in stores and proposed not in aliases, "candidate collision")
    for name, n in [("situ.cast_back", 3072), ("weighted", 3584), ("combine", 3584)]:
        t = ts[base + name + ".out"]
        require(
            t["producer"] == base + name
            and t["shape"]["value"] == ([1, 1, n] if name == "combine" else [1, 1, 16, n])
            and t["storage_dtype"]["value"] is None
            and t["stored_shape"]["value"] is None
            and t["storage_id"] == t["id"] + ".storage"
            and aliases[t["storage_id"]] == {t["id"]},
            name,
        )
    result = []
    for role in ROLES:
        down = role == "down"
        k, n = (3072, 3584) if down else (3584, 3072)
        prefix = base + role
        key = prefix + "_proj"
        y = ts[key + ".out"]
        sid = y["storage_id"]
        gather = prefix + "_gather"
        fmt = prefix + "_format"
        bank = ts[prefix + "_bank"]
        require(
            bank["storage_id"] == base + ("w2" if down else "w13") + "_weight.storage"
            and bank["shape"]["value"] == [896, k, n]
            and bank["consumers"] == [gather]
            and inputs[gather] == {ids, bank["id"]}
            and nodes[gather] == "gather_weights"
            and ts[gather + ".out"]["consumers"] == [fmt]
            and nodes[fmt] == "mxfp4_group_decode"
            and ts[fmt + ".out"]["shape"]["value"] == [16, k, n]
            and ts[fmt + ".out"]["consumers"] == [key],
            "bank " + role,
        )
        charge(metrics, gather, "logical_read", 16 * k * n * 17 // 32)
        require(
            nodes[key] == "expert_batched_matmul"
            and y["producer"] == key
            and y["role"] == "intermediate"
            and y["stored_shape"]["value"] is None
            and sid == key + ".out.storage"
            and aliases[sid] == {y["id"]}
            and stores[sid]["category"] == "activation"
            and stores[sid]["capacity"]["status"] == "unknown",
            key,
        )
        result.append(
            dict(
                layer=layer,
                role=role,
                node=key,
                storage=sid,
                consumer=y["consumers"][0],
                candidate_storage=None if down else proposed,
                conditional_dtype=None if down else "BF16",
                rows=None if down else 16,
                columns=None if down else 3072,
                offset_B=None if down else 6144 if role == "up" else 0,
                stride_B=None if down else 12288,
                view_B=None if down else 98304,
                write_owner=base + ("down_proj" if down else "gate_proj"),
                write_boundary=base + ("weighted.out" if down else "gate_up_proj.out.storage"),
            )
        )
    return result


def inspect(data):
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
        == [630, 1324, 1462],
        "v13 precision",
    )
    items = []
    for i in range(1, 93):
        items.extend(check_layer(i, ts, stores, aliases, inputs, metrics, nodes))
    require(
        {r["node"] for r in items} == {k for k, v in nodes.items() if v == "expert_batched_matmul"},
        "expert set",
    )
    return items


def scene(args):
    root, mode, name, sha = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_kda_projection_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, KDAProjectionProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-25-kda-projection-storage"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data)


def verify_candidates(items, prior):
    require(
        len(prior) == len(items) == 276 and {r["node"] for r in items} == prior.keys(), "coverage"
    )
    selected = set()
    for r in items:
        old = prior[r["node"]]
        require(
            r["storage"] == old["storage"]
            and (r["conditional_dtype"] or "") == old["conditional_dtype"]
            and all(
                ("" if r[k] is None else str(r[k])) == old[k]
                for k in ("rows", "offset_B", "stride_B")
            ),
            r["node"],
        )
        if r["role"] == "down":
            require(
                r["candidate_storage"] is None and r["write_boundary"].endswith(".weighted.out"),
                "unweighted",
            )
        else:
            selected.add(r["candidate_storage"])
    require(len(selected) == 92 and None not in selected, "layer identities")


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09g_v13_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    ledger_sha = "785c3fe632ff24560e0a56fddc76195c31b48ec6802f3be67ef1e8a70303fa46"
    raw = _read_verified(outputs / "m2f09/remaining/final/outputs.csv", ledger_sha, 1024**2)
    prior = {
        r["node"]: r
        for r in csv.DictReader(io.StringIO(raw.decode()))
        if r["operator"] == "expert_batched_matmul"
    }
    refs = verify(Path("sources"), outputs)
    windows, spans = plan(), rows()
    check_layout(windows, spans)
    args = [(outputs / "m2f09/v13", *case.split("-"), sha) for case, sha in cases.items()]
    common = None
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            if common is None:
                verify_candidates(items, prior)
                common = items
            require(items == common, case)
            print(case, "ok", flush=True)
    summary = dict(
        scope="F09-G",
        inputs=cases,
        sources=refs,
        prior_outputs_sha256=ledger_sha,
        execution_verified=False,
        product_updated=False,
        projections=len(common),
        conditional_bf16=sum(r["conditional_dtype"] == "BF16" for r in common),
        local_workspace_request_B=END,
        workspace13_B=W2,
        workspace2_B=END - W2,
        alignment_B=256,
        padding_B=0,
        separate_output_B=7168,
        overwritten_prefix_B=114688,
        unused_tail_after_gemm2_B=81920,
        fp32_reduce_scratch_B=None,
        actual_reservation_B=None,
        global_peak_B=None,
        additional_logical_traffic_B=0,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("projections", common), ("slices", spans), ("windows", windows)]:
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
