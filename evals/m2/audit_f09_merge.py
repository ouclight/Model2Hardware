"""F09-C: conditional MoE merge storage and active delta ownership on pinned v9."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from model2hardware.activation_conditions import verify_activation_conditions
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.runtime_profile import ADDRESS_PROFILES, load_runtime_baseline
from model2hardware.snapshots import DEFAULT_MANIFEST, _manifest_records, _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT
from model2hardware.torch_linear_sources import COMMIT

TORCH = "af8b8a2854e23a8236b5481597a466a5b1c489af59cdac5fba5819ff45a8de8b"
CHAIN = "bca3f561e3975c82a21d0c240357a72f5e21eec95d63a0dca6ca22098d87e4e3"
INPUTS = "025b39bd799fdbd4c54629291c7d7cc12e42ad1f7f897f1a3d7516b21d9530ce"
PHASE = "kimi3.decode.baseline.decode"
HISTORY = {
    "baseline": 4096,
    "rate": 4096,
    "first": 0,
    "history": 8192,
    **{f"s{i}": i for i in range(5758, 5762)},
}
ROW = 7168 * 2


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-C mismatch: {label}")


def sources(root):
    manifest = json.loads(_read_verified(Path("evals/m2/torch_merge_sources.json"), TORCH, 8192))
    require(manifest["commit"] == COMMIT and len(manifest["files"]) == 5, "torch receipt")
    for item in manifest["files"]:
        path = root / "runtimes/pytorch" / COMMIT / item["path"]
        raw = _read_verified(path, item["sha256"], item["bytes"])
        require(len(raw) == item["bytes"], item["path"])
    _, records = _manifest_records(DEFAULT_MANIFEST)
    path = "vllm/models/kimi_k3/nvidia/latent_moe_runner.py"
    item = records["runtime/" + path]
    _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / path, item["sha256"], item["bytes"])
    return dict(
        torch=COMMIT,
        torch_manifest=TORCH,
        latent_runner=item["sha256"],
        vllm=RUNTIME_COMMIT,
        model=MODEL_COMMIT,
        activation=verify_activation_conditions(root),
    )


def consumer(i):
    return PHASE + (f".layer.{i + 1:03d}.pre_attention" if i < 92 else ".final_attnres")


def proof(row, i):
    require(type(i) is int and 1 <= i <= 92, "MoE index")
    require(
        row["layer_index"] == i
        and row["node_id"] == f"{PHASE}.layer.{i:03d}.ffn"
        and row["consumer"] == consumer(i)
        and row["conditional_argument_types_complete"] is True
        and row["conditional_delta_dtype"] == "BF16"
        and row["baseline_delta_dtype"] is None
        and row["selected"] is False
        and row["blockers"] == [],
        i,
    )
    stages = row["stages"]
    require(
        [s["stage"] for s in stages]
        == [
            "pre_ffn",
            "latent_down",
            "prepare",
            "expert_gemm1_destination",
            "situ_destination",
            "expert_gemm2_destination",
            "moe_sum",
            "finalize",
            "latent_norm",
            "latent_up",
            "shared",
            "shared_routed_merge",
            "attnres_delta",
        ]
        and all(s["storage_dtype"] == "BF16" for s in stages),
        "producer types",
    )
    require(
        stages[-2]["compute_dtype"] is None and stages[-2]["accumulation_dtype"] is None,
        "merge precision",
    )


def credits(i):
    # F07 active-row accounting. The last call has no new block to save.
    blocks = (i + 12) // 12
    save = i < 92 and (i + 1) % 12 == 0
    return ((blocks + 2) * ROW, (2 + int(save)) * ROW)


def check_row(i, nodes, tensors, stores, inputs, aliases, metrics):
    base = f"{PHASE}.layer.{i:03d}."
    key = base + "ffn.merge"
    residual = base + "residual.add"
    upstream = [base + "ffn." + k for k in ("routed_up_proj", "shared.down_proj")]
    target = consumer(i)
    owner = target + ".cast_back"
    require(
        nodes[key]["operator"] == "add"
        and nodes[residual]["operator"] == "elementwise_add"
        and inputs[key] == {k + ".out" for k in upstream}
        and all(nodes[k]["operator"] == "matmul" for k in upstream),
        key,
    )
    require(
        len(inputs[residual]) == 2
        and key + ".out" in inputs[residual]
        and residual + ".out" in inputs[target + ".sources"],
        residual,
    )
    for src, users in [*((k, [key]) for k in upstream), (key, [residual])]:
        tid = src + ".out"
        t = tensors[tid]
        storage = t["storage_id"]
        require(
            t["producer"] == src
            and t["consumers"] == users
            and t["role"] == "intermediate"
            and t["shape"]["value"] == [1, 1, 7168]
            and storage == tid + ".storage"
            and aliases[storage] == 1
            and stores[storage]["category"] == "activation",
            tid,
        )
        require(t["storage_dtype"]["value"] is None and t["stored_shape"]["value"] is None, tid)
    out = tensors[key + ".out"]
    cap = stores[out["storage_id"]]["capacity"]
    require(
        cap["status"] == "unknown"
        and cap["value"] is None
        and cap["known_subtotal"] is None
        and out["compute_dtype"]["value"] is None
        and out["accumulation_dtype"]["value"] is None,
        key,
    )
    for name, value in (("macs", 0), ("flops", 7168), ("resident_capacity", 0)):
        m = metrics[key, name]
        require(m["value"] == value and m["status"] == "known", (key, name))

    def subtotal(node, field, size):
        m = metrics[node, "logical_" + field]
        require(
            m["unit"] == "B"
            and m["status"] == "incomplete"
            and m["value"] is None
            and m["known_subtotal"] == size,
            (node, field),
        )

    for src in upstream:
        subtotal(src, "write", ROW)
    subtotal(key, "read", 2 * ROW)
    subtotal(key, "write", ROW)
    read, write = credits(i)
    subtotal(owner, "read", read)
    subtotal(owner, "write", write)
    for field in ("logical_read", "logical_write"):
        m = metrics[residual, field]
        require(
            m["status"] == "unknown" and m["value"] is None and m["known_subtotal"] is None,
            residual,
        )
    return dict(
        layer=i,
        node=key,
        tensor=out["id"],
        storage=out["storage_id"],
        residual=residual,
        delta_owner=owner,
        logical_shape=[1, 1, 7168],
        conditional_stored_shape=[1, 7168],
        conditional_storage_dtype="BF16",
        compute_dtype=None,
        accumulation_dtype=None,
        conditional_payload_B=ROW,
        existing_read_B=2 * ROW,
        existing_write_B=ROW,
        delta_in_owner_B=ROW,
        owner_read_B=read,
        owner_write_B=write,
        simultaneous_three_rows_B=3 * ROW,
    )


def inspect(data, mode, name):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_address_{mode}.json"))
    s = data["scenario"]
    f = s["formats_and_conditions"]
    require(
        profile.activation in ADDRESS_PROFILES.values()
        and s["analysis_plan"] == profile.activation.plan
        and f["runtime_profile_sha256"]["value"] == profile.sha256
        and f["activation_case"]["value"] == "k3_f01_eager_marlin_v1"
        and f["moe_backend"]["value"] == "marlin"
        and s["batch_size"] == s["current_tokens"] == 1
        and f["model_dtype"]["value"] == "bfloat16"
        and f["parallelism"]["value"] == "TP=PP=DP=DCP=PCP=1;EP=SP=false"
        and f["runtime_profile_model_commit"]["value"] == MODEL_COMMIT
        and f["runtime_profile_runtime_commit"]["value"] == RUNTIME_COMMIT
        and s["history_tokens"] == HISTORY[name]
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and data["analysis"]["formula_version"] == "m2-resource-21-active-addresses"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    ir = data["ir"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    stores = {v["id"]: v for v in ir["storages"]}
    tensors = {t["id"]: t for t in ir["tensors"]}
    inputs = defaultdict(set)
    aliases = Counter()
    for t in tensors.values():
        aliases[t["storage_id"]] += 1
        for user in t["consumers"]:
            inputs[user].add(t["id"])
    metrics = {(m["node_id"], m["name"]): m["metric"] for m in data["analysis"]["metrics"]}
    rows = [check_row(i, nodes, tensors, stores, inputs, aliases, metrics) for i in range(1, 93)]
    require(
        {r["node"] for r in rows} == {k for k in nodes if k.endswith(".ffn.merge")}
        and len({r["delta_owner"] for r in rows}) == 92,
        "coverage",
    )
    return rows


def audit(base, outputs):
    refs = sources(Path("sources"))
    table = json.loads(_read_verified(outputs / "m2f01/table/verified/chain.json", CHAIN, 1024**2))
    require(len(table["layers"]) == 92 and table["backend_selected"] is None, "F01")
    for i, row in enumerate(table["layers"], 1):
        proof(row, i)
    inputs = json.loads(_read_verified(Path("evals/m2/f09c_v9_inputs.json"), INPUTS, 4096))
    require(
        set(inputs) == {f"{m}-{n}" for m in ("fused", "materialized") for n in HISTORY}, "scenes"
    )
    common = None
    for case, sha in sorted(inputs.items()):
        mode, name = case.split("-")
        data = json.loads(
            _read_verified(base / mode / name / "kimi3_decode.json", sha, MAX_INPUT_BYTES)
        )
        rows = inspect(data, mode, name)
        del data
        if common is None:
            common = rows
        require(rows == common, case)
        print(case, "ok", flush=True)
    return dict(
        scope="F09-C",
        product_updated=False,
        execution_verified=False,
        sources=refs,
        f01_sha256=CHAIN,
        inputs=inputs,
        layers=common,
        global_peak_B=None,
        additional_traffic_B=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/m2f09/v9"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input_dir, args.outputs)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "merge.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    with (args.output_dir / "layers.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result["layers"][0])
        writer.writeheader()
        writer.writerows(result["layers"])
