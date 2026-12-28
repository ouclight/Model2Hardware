"""F09-N: replay conditional activation lifetimes on pinned v20, outside product totals."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from evals.m2.audit_f09_merge import HISTORY, PHASE, ROW
from model2hardware.source_ids import RUNTIME_COMMIT

PINS = "be1aaa34a0c1621be8a45783bd3bfbd401772fc8ad648708347534d388628117"
CHAIN = "194c82d4a6f17bbcb053905d16741417d9ef19404eb78d786d5b8a00f9363723"
SOURCES = {
    "models/kimi_k3/nvidia/model.py": (
        "80463c1ca0e306716e7d07f6dc6f1a906ea17ee86a2c213fa960d0773e191d72"
    ),
    "models/kimi_k3/nvidia/mla.py": (
        "19e9b73af1dc022dee7c888a8d13438fddcbc7f7343beadcf2eb70d507850eed"
    ),
    "model_executor/layers/fused_moe/runner/moe_runner.py": (
        "d5172e7973de8ac9d57af11c59c6c856748b9303e716236d06465e2a71a5dcd9"
    ),
}
MODES = ("fused", "materialized")
MLA = {*range(3, 92, 4), 92}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-N mismatch: {label}")


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, path)
    return raw


def backbone():
    # Independently reconstruct F07-G including the prefix that spans the reset attention.
    edges = []
    for t in range(374):
        i, kind = divmod(t, 4)
        layer = f"{PHASE}.layer.{i:03d}."
        end = t + 2
        reads = 1
        if t == 0:
            src = PHASE + ".embedding.lookup"
            end = 3
        elif kind == 0:
            src = f"{PHASE}.layer.{i - 1:03d}.ffn." + ("down_proj" if i == 1 else "merge")
        elif kind == 2:
            src = layer + "attention.o_proj"
            if i % 12 == 0:
                end = min(374, t + 49)
        else:
            src = edges[-1]["consumer"]
        if t == 373:
            dst = "runtime.hidden_selection"
        elif t == 372:
            dst = PHASE + ".final_attnres.cast_back"
        else:
            dst = layer + ("pre_attention.cast_back", "attention", "pre_ffn.cast_back", "ffn")[kind]
            if kind == 1 and i in MLA:
                reads = 2
            if kind == 3 and i:
                reads = 3
        edges.append(dict(source=src, consumer=dst, start=t, end_exclusive=end, entry_reads=reads))
    return edges


def verify_edges(tensors, edges):
    seen = set()
    for e in edges:
        key = e["source"]
        item = tensors[key + ".out"]
        require(item["producer"] == key and item["consumers"], key)
        sid = item["storage_id"]
        require(sid not in seen, key)
        seen.add(sid)
        if e["start"]:
            require(
                item["storage_dtype"]["value"] == "BF16"
                and item["stored_shape"]["value"] == [1, 7168],
                key,
            )
        if e["start"] % 2:
            dst = e["consumer"] if e["start"] != 373 else PHASE + ".output.final_norm"
            require(any(x.startswith(dst + ".") for x in item["consumers"]), dst)
    require(len(seen) == 374, "handoffs")


def inspect(args):
    base, mode, name, digest = args
    path = base / mode / name / "kimi3_decode.json"
    data = json.loads(pinned(path, digest))
    s = data["scenario"]
    require(
        s["analysis_plan"].endswith(f".fusion_{mode}_v20")
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-32-fusion",
        name,
    )
    tensors = {t["id"]: t for t in data["ir"]["tensors"]}
    verify_edges(tensors, backbone())
    return mode, name, digest


def splits(history):
    # F09-J conditional M=N and no SM cap.
    return 1 << (max(1, (history + 1) // 512) - 1).bit_length()


def local(group, k, materialized, gate, overlap):
    # Return event labels, last input use (exclusive), unique allocation intervals.
    if group == "dense":
        return ["gate_up", "situ", "down"], 1, [("gate_up", 0, 2, 135168), ("situ", 1, 3, 67584)]
    if group == "KDA":
        return (
            ["merged", "f_b", "core", "conv", "recurrence", "copy", "norm", "project"],
            1,
            [
                ("merged", 0, 7, 98752),
                ("raw_gate", 1, 5, 24576),
                ("core", 2, 8, 24576),
                ("conv_out", 3, 5, 73728),
                ("recurrent_tmp", 4, 6, 24576),
                ("rstd", 6, 7, 384),
            ],
        )
    if group == "MoE":
        # The two Marlin workspaces are charged once through reduction.
        steps = [
            "route_down",
            "shared_gate",
            "shared_situ",
            "shared_down",
            "topk",
            "gemm1",
            "situ",
            "gemm2",
            "combine",
            "norm",
            "up",
            "merge",
        ]
        if overlap:
            steps[1:7] = ["topk+shared_gate", "gemm1+shared_situ", "situ+shared_down"]
        g = steps.index("gemm2") - 2
        return (
            steps,
            2,
            [
                ("router", 0, g, 3584),
                ("latent", 0, g + 1, 7168),
                ("shared_gate_up", 1, 3, 24576),
                ("shared_situ", 2, 4, 12288),
                ("shared_out", 3, g + 7, ROW),
                ("topk_ids_weights", g - 1, g + 4, 128),
                ("workspace13", g, g + 4, 114688),
                ("workspace2", g, g + 4, 196608),
                ("combine", g, g + 5, 7168),
                ("norm", g + 4, g + 6, 7168),
                ("up", g + 5, g + 7, ROW),
            ],
        )
    require(group == "MLA" and 0 <= gate <= 9 and k > 0, "MLA schedule")
    steps = [
        "qkv",
        "norm",
        "q_b",
        "attn_out",
        "absorb",
        "concat",
        "init",
        "stage1",
        "stage2",
        "expand",
        "sigmoid" if materialized else "fused_gate",
        "project",
    ]
    if materialized:
        steps.insert(11, "multiply")
    steps[gate] += "+gate_proj"
    windows = [
        ("qkv", 0, 6, 4224),
        ("gate", gate, 11, 24576),
        ("q_norm", 1, 3, 3072),
        ("kv_norm", 1, 6, 1024),
        ("q_heads", 2, 6, 36864),
        ("attn_out", 3, len(steps) - 1, 24576),
        ("absorbed", 4, 6, 98304),
        ("query", 5, 8, 110592),
        ("latent_out", 6, 10, 98304),
        ("lse", 6, 9, 192),
        ("mid", 7, 9, 196992 * k),
        ("gated", len(steps) - 2, len(steps), 24576),
    ]
    if materialized:
        windows.append(("sigmoid", 10, 12, 24576))
    return steps, gate + 1, windows


def timeline(k, materialized, gate, overlap):
    edges = backbone()
    ticks = []
    spans = {}
    starts = {}
    ends = {}

    def put(name, a, b, size):
        require(name not in spans and 0 <= a < b and size > 0, name)
        spans[name] = (a, b, size)

    for t, e in enumerate(edges):
        starts[t] = len(ticks)
        if not t or t % 2:
            ticks.append(("AttnRes" if t else "embedding", e["source"]))
            continue
        i = (t - 1) // 4
        group = ("MLA" if i in MLA else "KDA") if t % 4 == 2 else ("MoE" if i else "dense")
        module = edges[t - 1]["consumer"]
        steps, last, windows = local(group, k, materialized, gate, overlap)
        ticks.extend((group, module + ":" + step) for step in steps)
        ends[t - 1] = starts[t] + last
        for label, a, b, size in windows:
            require(b <= len(steps), label)
            put(module + ":" + label, starts[t] + a, starts[t] + b, size)
    u = starts[374] = len(ticks)
    ticks.extend(("output", x) for x in ["select", "norm", "head", "local_max", "winner"])
    put("selected", u, u + 2, ROW)
    put("normalized", u + 1, u + 3, ROW)
    put("logits", u + 2, u + 4, 327680)
    put("maxima", u + 3, u + 5, 640)
    put("ids", u + 3, u + 5, 1280)
    put("winner", u + 4, u + 5, 8)
    starts[375] = u + 1
    put("blocks", 1, u, 8 * ROW)
    for t, e in enumerate(edges):
        a = starts[t + 1] - 1
        b = ends.get(t, starts[e["end_exclusive"]])
        put(e["source"], a, b, ROW)
    return ticks, spans


def sweep(ticks, spans):
    changes = defaultdict(list)
    for name, (a, b, size) in spans.items():
        require(0 <= a < b <= len(ticks) and size > 0, name)
        changes[a].append((name, size))
        changes[b].append((name, -size))
    active = {}
    peaks = {}
    for i, (group, event) in enumerate(ticks):
        for name, delta in changes[i]:
            if delta < 0:
                del active[name]
            else:
                active[name] = delta
        total = sum(active.values())
        for key in ("all", group):
            if key not in peaks or total > peaks[key]["bytes"]:
                peaks[key] = dict(bytes=total, tick=i, event=event, live=dict(active))
    return peaks


def audit(root, out, jobs):
    pins = json.loads(pinned(Path(__file__).with_name("f09n_v20_inputs.json"), PINS))
    chain = json.loads(pinned(root / "m2f07/chain/verified/baseline.json", CHAIN))
    require(backbone() == chain["handoffs"]["edges"], "F07-G")
    for path, digest in SOURCES.items():
        pinned(Path("sources/runtimes/vllm") / RUNTIME_COMMIT / "vllm" / path, digest)
    tasks = [(root / "m2f09/v20", m, n, pins[m + "-" + n]) for m in MODES for n in HISTORY]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = list(pool.map(inspect, tasks))
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    with (
        (out / "intervals.csv").open("w", newline="") as f,
        (out / "events.csv").open("w", newline="") as g,
    ):
        rows = csv.writer(f)
        events = csv.writer(g)
        rows.writerow(["schedule", "object", "start", "end_exclusive", "bytes"])
        events.writerow(["schedule", "tick", "group", "event"])
        for mode in MODES:
            for k in sorted({splits(h) for h in HISTORY.values()}):
                for gate in range(10):
                    for overlap in (False, True):
                        key = f"{mode}-k{k}-gate{gate}-" + ("overlap" if overlap else "serial")
                        ticks, spans = timeline(k, mode == "materialized", gate, overlap)
                        peaks = sweep(ticks, spans)
                        require(len(peaks) == 8, "regions")
                        results[key] = peaks
                        rows.writerows((key, n, *v) for n, v in sorted(spans.items()))
                        events.writerows((key, i, *v) for i, v in enumerate(ticks))
    report = dict(
        scope="F09-N",
        sources=SOURCES,
        chain_sha256=CHAIN,
        inputs=[
            dict(mode=m, scene=n, history=HISTORY[n], splits=splits(HISTORY[n]), sha256=d)
            for m, n, d in cases
        ],
        conditional_peaks=results,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
        selected=False,
    )
    (out / "summary.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    audit(args.outputs, args.output_dir, args.jobs)
