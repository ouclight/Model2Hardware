"""F09-E: verify remaining v11 FFN projections and model disjoint Gate/Up views."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from evals.m2.audit_f09_contractions import FIELDS, require, verify_sources
from evals.m2.audit_f09_merge import CHAIN, HISTORY, PHASE, proof
from model2hardware.activation_analysis import trace_prefix
from model2hardware.attnres_analysis import parameter_calls
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.kda_producer_sources import TREE_SHA256, inventory
from model2hardware.kimi3 import _layer_kinds
from model2hardware.loading_analysis import normalize_case
from model2hardware.mlp_analysis import layer_boundaries
from model2hardware.runtime_profile import ProjectionProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified, load_kimi3_sources

RECEIPT = "b1ab213741c35ad1b2a320c1aa7a3fece70d470427511b215773ce9c7d5cddbd"
INPUTS = "8a8ca0d06ed459f4fc7a1ddf185b64989264e82821bed4f3ee6701191fa5a9b5"
H = 7168


def evidence(root):
    refs = verify_sources(root)
    folder, tree = inventory(root)
    manifest = json.loads(_read_verified(Path("evals/m2/ffn_situ_sources.json"), RECEIPT, 4096))
    require(
        manifest["commit"] == refs["vllm"] and manifest["tree_sha256"] == TREE_SHA256,
        "SiTU revision",
    )
    for item in manifest["files"]:
        name = item["path"]
        record = tree[name]
        data = _read_verified(folder / name, item["sha256"], item["bytes"])
        require(
            len(data) == item["bytes"] == record["size"] and record["sha"] == item["git_blob_sha1"],
            name,
        )
    # The dispatch key is the merged weight shape, never a single logical slice.
    shapes = [(67584, H), (H, 33792), (12288, H), (3584, H)]
    require(set(shapes).isdisjoint(refs["skinny_shapes"]), "linear dispatch")
    return dict(**refs, situ_receipt=RECEIPT, physical_weight_shapes=shapes)


def targets(i):
    layer = f"{PHASE}.layer.{i:03d}."
    ffn = layer + "ffn."
    pair = ffn + ("shared." if i else "")
    d = 6144 if i else 33792
    param = f"language_model.model.layers.{i}." + ("block_sparse_moe." if i else "mlp.")
    for j, role in enumerate(("gate", "up")):
        yield dict(
            layer=i,
            role=role,
            node=pair + role + "_proj",
            source=layer + "pre_ffn.cast_back",
            consumer=pair + "situ." + role + "_float",
            checkpoint=param + ("shared_experts." if i else "") + role + "_proj.weight",
            k=H,
            n=d,
            owner=pair + "gate_proj",
            offset_B=j * 2 * d,
            buffer_B=4 * d,
            candidate_storage=pair + "gate_up_proj.out.storage",
        )
    key = ffn + ("routed_down_proj" if i else "down_proj")
    n = 3584 if i else H
    yield dict(
        layer=i,
        role="routed_down" if i else "dense_down",
        node=key,
        source=layer + "pre_ffn.cast_back" if i else pair + "situ.cast_back",
        consumer=ffn + "selected_experts.dispatch" if i else layer + "residual.add",
        checkpoint=param + ("routed_expert_down_proj.weight" if i else "down_proj.weight"),
        k=H if i else d,
        n=n,
        owner=key,
        offset_B=0,
        buffer_B=2 * n,
        candidate_storage=key + ".out.storage",
    )


def parameters(root, outputs):
    model = load_kimi3_sources(root)
    cfg, cp = model.text_config, model.checkpoint
    table = json.loads(_read_verified(outputs / "m2f01/table/verified/chain.json", CHAIN, 1024**2))
    case = normalize_case(cfg["quantization_config"], "KimiK3ForConditionalGeneration")
    require(
        len(table["layers"]) == 92
        and table["backend_selected"] is None
        and case["hook_applies"]
        and case["linear_method_under_conditions"] == "UnquantizedLinearMethod"
        and all(
            cfg[k] == v
            for k, v in dict(
                hidden_size=H,
                intermediate_size=33792,
                moe_intermediate_size=3072,
                num_shared_experts=2,
                routed_expert_hidden_size=3584,
                hidden_act="situ",
                activation_situ_beta=4,
                activation_situ_linear_beta=25,
                first_k_dense_replace=1,
            ).items()
        ),
        "FFN case",
    )
    kinds = [k for k, _ in _layer_kinds(cfg)]
    prefix = trace_prefix(
        kinds, cfg["attn_res_block_size"], seed_dtype="BF16", linear_preserves=True
    )
    calls = parameter_calls(PHASE, cfg, cp, prefix)
    layers = layer_boundaries(cfg, cp, calls, PHASE)
    require(len(layers) == 93 and len(calls) == 187, "layers")
    for i, layer in enumerate(layers):
        if i:
            proof(table["layers"][i - 1], i)
        require(
            layer["layer_index"] == i
            and layer["input_dtype_under_conditions"] == "BF16"
            and layer["all_dense_or_shared_projections_ignored"]
            and layer["shared_output_dtype" if i else "dense_output_dtype"] == "BF16",
            i,
        )
        for item in targets(i):
            name = item["checkpoint"]
            w = cp.entries[name]
            require(
                w.name == name
                and w.shape == (item["n"], item["k"])
                and w.dtype == "BF16"
                and w.nbytes == 2 * item["k"] * item["n"]
                and w.header in cp.files
                and not any(
                    name.removesuffix(".weight") + s in cp.entries
                    for s in (".weight_packed", ".weight_scale", ".bias")
                ),
                name,
            )


def charge(metrics, key, field, value):
    m = metrics[key, field]
    unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
    state = "unknown" if value is None else ("incomplete" if unit == "B" else "known")
    require(
        (m["unit"], m["status"], m["value"], m["known_subtotal"])
        == (
            unit,
            state,
            value if state == "known" else None,
            value if state == "incomplete" else None,
        ),
        (key, field),
    )


def inspect_output(item, nodes, tensors, stores, aliases, inputs, metrics):
    key, k, n, role = (item[f] for f in ("node", "k", "n", "role"))
    src = item["source"]
    x, w, y = (tensors[t] for t in (src + ".out", key + ".weight", key + ".out"))
    sid = y["storage_id"]
    paired = role in ("gate", "up")
    weight_id = item["candidate_storage"].removesuffix(".out.storage") + ".weight.storage"
    require(
        nodes[key]["operator"] == "matmul"
        and nodes[key]["support"] == "represented"
        and inputs[key] == {x["id"], w["id"]}
        and x["producer"] == src
        and x["shape"]["value"] == [1, 1, k]
        and w["role"] == "weight"
        and w["consumers"] == [key]
        and w["shape"]["value"] == [k, n]
        and w["stored_shape"]["value"] == [n, k]
        and w["storage_dtype"]["value"] == "BF16"
        and w["storage_id"] == weight_id
        and aliases[weight_id] == (2 if paired else 1)
        and stores[weight_id]["capacity"]["value"] == 2 * k * n * (2 if paired else 1),
        key + " input",
    )
    require(
        y["producer"] == key
        and y["consumers"] == [item["consumer"]]
        and y["role"] == "intermediate"
        and y["shape"]["value"] == [1, 1, n]
        and all(y[f]["value"] is None for f in (*FIELDS, "stored_shape"))
        and sid == key + ".out.storage"
        and aliases[sid] == 1
        and stores[sid]["category"] == "activation"
        and stores[sid]["capacity"]["status"] == "unknown"
        and (not paired or item["candidate_storage"] not in stores),
        key + " output",
    )
    charge(metrics, key, "macs", k * n)
    charge(metrics, key, "flops", 2 * k * n)
    charge(metrics, key, "resident_capacity", 2 * k * n * (2 if paired else 1))
    charge(metrics, key, "logical_read", 2 * k * n + (0 if role == "up" else 2 * k))
    charge(metrics, key, "logical_write", None if role == "up" else item["buffer_B"])
    return dict(
        **item,
        current_storage=sid,
        conditional_storage_dtype="BF16",
        stored_shape=[1, n],
        slice_B=2 * n,
        compute_dtype=None,
        accumulation_dtype=None,
    )


def buffers(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["candidate_storage"]].append(r)
    result = []
    for sid, parts in sorted(groups.items()):
        first = parts[0]
        size = first["buffer_B"]
        roles = [r["role"] for r in parts]
        require(roles in (["gate", "up"], ["dense_down"], ["routed_down"]), sid)
        offset = 0
        for r in parts:
            require(
                r["layer"] == first["layer"]
                and r["owner"] == first["node"]
                and r["offset_B"] == offset
                and r["buffer_B"] == size
                and r["slice_B"] == 2 * r["n"]
                and r["n"] == first["n"]
                and r["source"] == first["source"],
                sid,
            )
            offset += r["slice_B"]
        require(offset == size, sid)
        result.append(
            dict(
                storage=sid,
                layer=first["layer"],
                write_owner=first["owner"],
                payload_B=size,
                physical_shape=[1, size // 2],
                logical_outputs=len(parts),
            )
        )
    return result


def inspect(data):
    ir = data["ir"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {s["id"]: s for s in ir["storages"]}
    aliases = Counter(t["storage_id"] for t in ir["tensors"])
    inputs = defaultdict(set)
    for t in ir["tensors"]:
        for user in t["consumers"]:
            inputs[user].add(t["id"])
    metrics = {(m["node_id"], m["name"]): m["metric"] for m in data["analysis"]["metrics"]}
    rows = []
    for i in range(93):
        trio = list(targets(i))
        for item in trio:
            rows.append(inspect_output(item, nodes, tensors, stores, aliases, inputs, metrics))
        pair = trio[0]["node"].removesuffix("gate_proj")
        charge(metrics, pair + "situ.cast_back", "logical_read", trio[0]["buffer_B"])
        charge(metrics, pair + "situ.cast_back", "logical_write", 2 * trio[0]["n"])
        if i:
            ffn = pair.removesuffix("shared.")
            charge(metrics, ffn + "selected_experts.gate_proj", "logical_read", 7168)
            require(
                inputs[ffn + "selected_experts.dispatch"]
                == {ffn + "routed_down_proj.out", ffn + "router.topk.out"},
                "dispatch",
            )
        else:
            charge(metrics, PHASE + ".layer.001.pre_attention.cast_back", "logical_read", 43008)
            require(
                PHASE + ".layer.000.residual.add.out"
                in inputs[PHASE + ".layer.001.pre_attention.sources"],
                "dense delta",
            )
    require(len(rows) == len({r["node"] for r in rows}) == 279, "FFN coverage")
    return rows


def scene(path, case, sha):
    mode, name = case.split("-")
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_projection_{mode}.json"))
    data = json.loads(
        _read_verified(path / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
    )
    s = data["scenario"]
    require(
        isinstance(p.activation, ProjectionProfile)
        and s["analysis_plan"] == p.activation.plan
        and s["formats_and_conditions"]["runtime_profile_sha256"]["value"] == p.sha256
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and s["batch_size"] == s["current_tokens"] == 1
        and data["analysis"]["formula_version"] == "m2-resource-23-moe-projection-storage"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        case,
    )
    return inspect(data)


def audit(outputs, out):
    root = Path("sources")
    refs = evidence(root)
    parameters(root, outputs)
    cases = json.loads(_read_verified(Path("evals/m2/f09e_v11_inputs.json"), INPUTS, 4096))
    require(
        set(cases) == {m + "-" + n for m in ("fused", "materialized") for n in HISTORY}, "matrix"
    )
    common = None
    for case, sha in sorted(cases.items()):
        rows = scene(outputs / "m2f09/v11", case, sha)
        if common is None:
            common = rows
        require(common == rows, case)
        print(case, "ok", flush=True)
    plans = buffers(common)
    require(
        len(plans) == 186 and sum(b["logical_outputs"] == 2 for b in plans) == 93, "buffer coverage"
    )
    report = dict(
        scope="F09-E",
        product_updated=False,
        execution_verified=False,
        inputs=cases,
        f01_sha256=CHAIN,
        sources=refs,
        logical_outputs=len(common),
        candidate_buffers=len(plans),
        existing_output_write_subtotal_B=sum(p["payload_B"] for p in plans),
        additional_traffic_B=0,
        global_peak_B=None,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    )
    for name, table in (("outputs", common), ("buffers", plans)):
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
