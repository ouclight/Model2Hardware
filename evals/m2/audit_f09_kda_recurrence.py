"""F09-K: audit internal matvecs in the single-token packed KDA kernel."""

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
from evals.m2.audit_f09_mla_bmm import LEDGER, known
from evals.m2.audit_f09_remaining import OPS, evidence
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.kda_activation import evidence as kda_sources
from model2hardware.linear_path_sources import output_dependencies
from model2hardware.runtime_profile import MLAAttentionProfile, load_runtime_baseline
from model2hardware.snapshots import RUNTIME_RECURRENCE, _read_verified, load_kimi3_sources
from model2hardware.source_ids import RUNTIME_COMMIT

INPUTS = "768c1b689c7996abea5de8dd03bb1db9379466eeb03ee8dba087acb994085eb2"
REGION = "docs/M2_F02_CONVOLUTION_SPEC.md#3-区域与唯一归属"
COPY = "docs/M2_F07_INTEGRATION_SPEC.md#31-条件增量"
VECTOR = [1, 1, 96, 128]
STATE = [1, 96, 128, 128]


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-K mismatch: {label}")


def kernel_sites(raw):
    # Limit inspection to packed Decode. The generic recurrent wrapper tunes BV differently.
    fn = next(
        f
        for f in ast.parse(raw).body
        if isinstance(f, ast.FunctionDef) and f.name == "fused_recurrent_kda_packed_decode_kernel"
    )
    # The two sums have equal extents but must observe different versions of state.
    body = [ast.unparse(stmt) for stmt in fn.body]
    decay = body.index("b_state *= exp(b_gate[None, :])")
    require(
        body[decay + 1] == "b_v -= tl.sum(b_state * b_k[None, :], axis=1)"
        and body[decay + 3 : decay + 8]
        == [
            "b_v *= b_beta",
            "b_state += b_v[:, None] * b_k[None, :]",
            "b_out = tl.sum(b_state * b_q[None, :], axis=1)",
            "tl.store(p_out, b_out.to(p_out.dtype.element_ty), mask=mask_v)",
            "tl.store(p_state, b_state.to(p_state.dtype.element_ty), mask=mask_state)",
        ],
        "packed recurrence order",
    )
    guards = [
        x for x in fn.body if isinstance(x, ast.If) and ast.unparse(x.test) == "state_idx <= 0"
    ]
    require(
        len(guards) == 1
        and guards[0].lineno < fn.body[decay].lineno
        and isinstance(guards[0].body[-1], ast.Return),
        "positive slot guard",
    )
    calls = sorted((a for a in ast.walk(fn) if isinstance(a, ast.Call)), key=lambda x: x.lineno)
    events = []
    for a in calls:
        name = ast.unparse(a.func)
        if name == "tl.store":
            events.append(("store", ast.unparse(a.args[0])))
        elif name == "tl.sum" and any(k.arg == "axis" for k in a.keywords):
            require(
                len(a.keywords) == 1 and ast.unparse(a.keywords[0].value) == "1", "reduction axis"
            )
            events.append(("sum", ast.unparse(a.args[0])))
    require(
        events
        == [
            ("store", "p_out"),
            ("sum", "b_state * b_k[None, :]"),
            ("sum", "b_state * b_q[None, :]"),
            ("store", "p_out"),
            ("store", "p_state"),
        ],
        "packed stores",
    )
    return events


def tiles():
    # Offsets from the active slot and the BF16 temporary output base, respectively.
    rows = []
    state = out = 0
    for head in range(96):
        for block in range(4):
            start = head * 128 + block * 32
            require((state, out) == (start * 128 * 4, start * 2), "tile coverage")
            rows.append(
                dict(
                    head=head,
                    v_block=block,
                    v_start=block * 32,
                    v_end=(block + 1) * 32,
                    k_width=128,
                    state_offset_B=state,
                    state_span_B=32 * 128 * 4,
                    output_offset_B=out,
                    output_span_B=32 * 2,
                    macs_per_matvec=32 * 128,
                )
            )
            state += 32 * 128 * 4
            out += 32 * 2
    require(state == 6291456 and out == 24576, "tile totals")
    return rows


def check_layer(i, ts, stores, aliases, inputs, metrics, nodes):
    a = f"{PHASE}.layer.{i:03d}.attention."
    p = a + "recurrence."
    rules = {
        "state_float": ("cast", [a + "recurrent.before"], STATE, 6291460),
        "state_decay": ("multiply", [p + "state_float.out", p + "decay_keys.out"], STATE, 0),
        "prediction": (
            "state_matvec",
            [p + "state_decay.out", p + "k_l2.normalize.out"],
            VECTOR,
            0,
        ),
        "error": ("subtract", [a + "convolution.v.out", p + "prediction.out"], VECTOR, 24576),
        "delta": ("multiply", [p + "error.out", p + "beta_heads.out"], VECTOR, 0),
        "outer": ("outer_product", [p + "delta.out", p + "k_l2.normalize.out"], STATE, 0),
        "update": ("add", [p + "state_decay.out", p + "outer.out"], STATE, 0),
        "readout": ("state_matvec", [p + "update.out", p + "q_scale.out"], VECTOR, 0),
        "q_scale": ("scale", [p + "q_l2.normalize.out"], VECTOR, 0),
        "k_l2.normalize": ("multiply", [p + "k_l2.cast.out", p + "k_l2.rsqrt.out"], VECTOR, 0),
    }
    users = defaultdict(set)
    for role, (_, args, _, _) in rules.items():
        for tid in args:
            users[tid].add(p + role)
    users[p + "update.out"].add(a + "recurrent_write")
    users[p + "readout.out"].add(p + "cast_back")
    for role, (op, args, shape, read) in rules.items():
        key = p + role
        t = ts[key + ".out"]
        require(
            nodes[key] == op
            and inputs[key] == set(args)
            and t["producer"] == key
            and t["shape"]["value"] == shape
            and t["compute_dtype"]["value"] == "FP32"
            and sorted(t["consumers"]) == sorted(users[key + ".out"]),
            key,
        )
        known(metrics, key, read, 0, REGION)
    for channel in "qkv":
        t = ts[a + "convolution." + channel + ".out"]
        require(t["storage_dtype"]["value"] == "BF16" and t["shape"]["value"] == VECTOR, channel)
    for channel in "qk":
        cast = p + channel + "_l2.cast"
        require(
            inputs[cast] == {a + "convolution." + channel + ".out"} and nodes[cast] == "cast",
            "qk cast",
        )
        known(metrics, cast, 24576, 0, REGION)
    write = a + "recurrent_write"
    sid = a + "recurrent.storage"
    cap = stores[sid]["capacity"]
    ids = {a + "recurrent.before", write + ".out"}
    require(
        aliases[sid] == ids
        and stores[sid]["category"] == "persistent_state"
        and (cap["status"], cap["known_subtotal"]) == ("incomplete", 6291456)
        and nodes[write] == "state_write"
        and inputs[write] == {p + "update.out"}
        and ts[write + ".out"]["producer"] == write,
        sid,
    )
    for tid in ids:
        t = ts[tid]
        require(
            t["storage_id"] == sid
            and t["shape"]["value"] == STATE
            and t["storage_dtype"]["value"] == "FP32"
            and t["stored_shape"]["value"] == [96, 128, 128],
            tid,
        )
    known(metrics, write, 0, 6291456, REGION)
    cast = p + "cast_back"
    tmp = ts[cast + ".out"]
    require(
        nodes[cast] == "cast"
        and inputs[cast] == {p + "readout.out"}
        and tmp["producer"] == cast
        and tmp["storage_dtype"]["value"] == "BF16"
        and tmp["shape"]["value"] == VECTOR
        and tmp["storage_id"] == cast + ".out.storage"
        and aliases[tmp["storage_id"]] == {cast + ".out", a + "output_gated.out", a + "flatten.out"}
        and stores[tmp["storage_id"]]["capacity"]["status"] == "unknown",
        cast,
    )
    for field, value in (("logical_read", 24576), ("logical_write", 49152)):
        charge(metrics, cast, field, value)
        require(metrics[cast, field]["formula_ref"] == COPY, "copy owner")
    rows = []
    for role, source, user in (
        ("prediction", "state_decay", "error"),
        ("readout", "update", "cast_back"),
    ):
        key = p + role
        t = ts[key + ".out"]
        sid = key + ".out.storage"
        require(
            t["storage_id"] == sid
            and aliases[sid] == {key + ".out"}
            and stores[sid]["category"] == "activation"
            and stores[sid]["capacity"]["status"] == "unknown"
            and all(
                t[f]["value"] is None
                for f in ("storage_dtype", "stored_shape", "accumulation_dtype")
            ),
            key,
        )
        charge(metrics, key, "macs", 1572864)
        charge(metrics, key, "flops", 3145728)
        rows.append(
            dict(
                layer=i,
                node=key,
                role=role,
                state_input=p + source + ".out",
                consumer=p + user,
                storage=sid,
                compute_dtype="FP32",
                accumulation_dtype=None,
                storage_dtype=None,
                materialization="internal_reduction",
                independent_write_B=0,
                macs=1572864,
                flops=3145728,
            )
        )
    return rows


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
        "v17 precision",
    )

    rows = [
        row for i in layers for row in check_layer(i, ts, stores, aliases, inputs, metrics, nodes)
    ]

    require(
        len(stores) == 17033
        and len(stores.keys() - aliases.keys()) == 327
        and aliases.keys() <= stores.keys(),
        "storage inventory",
    )
    return rows


def scene(args):
    root, mode, name, sha, layers = args
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_attention_{mode}.json"))
    data = json.loads(
        _read_verified(root / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, MLAAttentionProfile)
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
        and all(
            s["formats_and_conditions"][k]["value"] == v
            for k, v in {
                "mla_attention_case": "k3_grouped_triton_mla_bf16_v1",
                "kda_decode_backend": "triton",
                "kda_projection_case": "k3_eager_bf16_qkvgfab_v1",
                "kda_state_slot_policy": "valid_positive_active_slot",
                "speculative_config": "disabled",
                "num_spec": "0",
                "use_kda_recoverssm": "false",
                "use_replayssm": "false",
                "kda_recurrent_state_dtype": "float32",
            }.items()
        )
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-29-mla-attention"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    return inspect(data, layers)


def audit(outputs, out, jobs):
    cases = json.loads(_read_verified(Path("evals/m2/f09k_v17_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    raw = _read_verified(outputs / "m2f09/remaining/final/outputs.csv", LEDGER, 1024**2)
    prior = {
        r["node"]: r
        for r in csv.DictReader(io.StringIO(raw.decode()))
        if r["group"] == "kda_internal"
    }
    root = Path("sources")
    kda, refs = evidence(root, outputs)
    layers = sorted(kda)
    linear = load_kimi3_sources(root).text_config["linear_attn_config"]
    require(
        linear["gate_lower_bound"] == -5 and layers == [v - 1 for v in linear["kda_layers"]],
        "KDA layers",
    )
    refs["kda"] = kda_sources(root)
    refs["triton_reference"] = output_dependencies(root)
    sha = next(r["sha256"] for r in refs["kda"] if r["path"] == RUNTIME_RECURRENCE)
    raw = _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / RUNTIME_RECURRENCE, sha, 1024**2)
    refs["packed_sites"] = kernel_sites(raw)
    args = [(outputs / "m2f09/v17", *case.split("-"), sha, layers) for case, sha in cases.items()]
    common = None
    require(len(prior) == 138, "prior ledger")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for case, items in zip(cases, pool.map(scene, args), strict=True):
            require(len(items) == 138 and {r["node"] for r in items} == prior.keys(), case)
            for row in items:
                old = prior[row["node"]]
                require(
                    row["storage"] == old["storage"]
                    and json.loads(old["aliases"]) == [row["node"] + ".out"]
                    and old["compute"] == "FP32"
                    and not old["conditional_dtype"]
                    and not old["accumulation"],
                    case,
                )
            if common is None:
                common = items
            require(common == items, case)
            print(case, "ok", flush=True)
    require(common is not None, "missing results")
    summary = dict(
        scope="F09-K",
        inputs=cases,
        sources=refs,
        prior_outputs_sha256=LEDGER,
        execution_verified=False,
        product_updated=False,
        internal_matvecs=len(common),
        storage_unknown=254,
        compute_unknown=1324,
        accumulation_unknown=1462,
        existing_macs=sum(r["macs"] for r in common),
        existing_flops=sum(r["flops"] for r in common),
        additional_logical_traffic_B=0,
        per_layer=dict(
            programs=384,
            BK=128,
            BV=32,
            state_active_B=6291456,
            state_index_B=4,
            bf16_temporary_B=24576,
            copy_to_core_B=24576,
        ),
        spill_B=None,
        global_peak_B=None,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    for name, table in [("reductions", common), ("tiles", tiles())]:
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
