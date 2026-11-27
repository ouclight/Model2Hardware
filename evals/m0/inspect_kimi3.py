"""Offline metadata cross-checks for M0; never instantiate the model.

Reports are audit artifacts, not a WorkloadIR or a product data contract.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from collect_kimi3 import json_bytes, verify
from evidence_layout import Evidence


def layer_table(config: dict) -> list[dict]:
    count = config["num_hidden_layers"]
    kda = config["linear_attn_config"]["kda_layers"]
    full = config["linear_attn_config"]["full_attn_layers"]
    if len(kda) != len(set(kda)) or len(full) != len(set(full)):
        raise ValueError("Duplicate layer entries")
    if set(kda) & set(full) or set(kda) | set(full) != set(range(1, count + 1)):
        raise ValueError("Layer lists must partition all decoder layers")
    return [{
        "code_index": i, "display_layer": i + 1,
        "attention": "KDA" if i + 1 in kda else "MLA",
        "ffn": "MoE" if config["num_experts"] is not None
        and i >= config["first_k_dense_replace"]
        and i % config["moe_layer_freq"] == 0 else "dense",
        "attnres_new_block": i % config["attn_res_block_size"] == 0,
    } for i in range(count)]


def nonexpert_shapes(c: dict, layers: list[dict]) -> dict[str, list[int]]:
    """Logical shapes derived from the reviewed constructors, not header samples."""
    h, heads = c["hidden_size"], c["num_attention_heads"]
    kh, kd = c["linear_attn_config"]["num_heads"], c["linear_attn_config"]["head_dim"]
    qrank, kvrank = c["q_lora_rank"], c["kv_lora_rank"]
    nope, extra, vd = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    latent, inter = c["routed_expert_hidden_size"], c["moe_intermediate_size"]
    result = {
        "language_model.model.embed_tokens.weight": [c["vocab_size"], h],
        "language_model.lm_head.weight": [c["vocab_size"], h],
        "language_model.model.norm.weight": [h],
        "language_model.model.output_attn_res_norm.weight": [h],
        "language_model.model.output_attn_res_proj.weight": [1, h],
    }
    for layer in layers:
        prefix = f"language_model.model.layers.{layer['code_index']}."
        shapes = {f"{name}.weight": [h] for name in (
            "input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm")}
        shapes.update({f"{name}.weight": [1, h] for name in ("self_attention_res_proj", "mlp_res_proj")})
        if layer["attention"] == "KDA":
            shapes.update({f"self_attn.{name}_proj.weight": [kh * kd, h] for name in ("q", "k", "v", "g")})
            shapes.update({f"self_attn.{name}_conv1d.weight": [kh * kd, 1, c["linear_attn_config"]["short_conv_kernel_size"]] for name in ("q", "k", "v")})
            shapes.update({"self_attn.o_proj.weight": [h, kh * kd], "self_attn.o_norm.weight": [kd],
                           "self_attn.b_proj.weight": [kh, h], "self_attn.f_a_proj.weight": [kd, h],
                           "self_attn.f_b_proj.weight": [kh * kd, kd], "self_attn.dt_bias": [kh * kd],
                           "self_attn.A_log": [kh]})
        else:
            shapes.update({"self_attn.q_a_proj.weight": [qrank, h], "self_attn.q_a_layernorm.weight": [qrank],
                           "self_attn.q_b_proj.weight": [heads * (nope + extra), qrank],
                           "self_attn.kv_a_proj_with_mqa.weight": [kvrank + extra, h],
                           "self_attn.kv_a_layernorm.weight": [kvrank],
                           "self_attn.kv_b_proj.weight": [heads * (nope + vd), kvrank],
                           "self_attn.o_proj.weight": [h, heads * vd], "self_attn.g_proj.weight": [heads * vd, h]})
        if layer["ffn"] == "dense":
            ffn_prefix, inner = "mlp", c["intermediate_size"]
        else:
            ffn_prefix, inner = "block_sparse_moe.shared_experts", inter * c["num_shared_experts"]
            shapes.update({"block_sparse_moe.gate.weight": [c["num_experts"], h],
                           "block_sparse_moe.gate.e_score_correction_bias": [c["num_experts"]],
                           "block_sparse_moe.routed_expert_down_proj.weight": [latent, h],
                           "block_sparse_moe.routed_expert_up_proj.weight": [h, latent],
                           "block_sparse_moe.routed_expert_norm.weight": [latent]})
        shapes.update({f"{ffn_prefix}.gate_proj.weight": [inner, h],
                       f"{ffn_prefix}.up_proj.weight": [inner, h],
                       f"{ffn_prefix}.down_proj.weight": [h, inner]})
        result.update({prefix + name: shape for name, shape in shapes.items()})
    return result


def inspect(root: Path, destination: Path, sources_root: Path | None = None):
    evidence = Evidence(root, sources_root)
    verify(str(root), sources_root)
    config = json.loads(evidence.path("model/config.json").read_bytes())["text_config"]
    index = json.loads(evidence.path("model/model.safetensors.index.json").read_bytes())
    manifest = evidence.manifest
    layers = layer_table(config)
    expected_nonexpert = nonexpert_shapes(config, layers)
    observed_nonexpert = set()
    storage_shape_differences = []
    weight_map = index["weight_map"]
    checks = []

    def check(name, passed, **details):
        checks.append({"name": name, "passed": bool(passed), **details})

    runtime_tree = json.loads(evidence.path("runtime/tree.json").read_bytes())
    runtime_blobs = {item["path"]: item["sha"] for item in runtime_tree["tree"]
                     if item["type"] == "blob"}
    metadata = json.loads(evidence.path("model_metadata.json").read_bytes())
    model_files = {item["rfilename"]: item for item in metadata["siblings"]}
    check("model_metadata_commit", metadata["sha"] == manifest["model_commit"])
    check("runtime_tree_commit", runtime_tree["sha"] == manifest["runtime_commit"])
    for record in manifest["files"]:
        path = record["path"]
        if path.startswith("model/") or path.startswith("runtime/") and path != "runtime/tree.json":
            data = evidence.path(path).read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            if path.startswith("model/"):
                entry = model_files[path.removeprefix("model/")]
                match = hashlib.sha256(data).hexdigest() == entry["lfs"]["sha256"] if "lfs" in entry else blob == entry["blobId"]
                check(f"upstream_hash:{path}", match and len(data) == entry["size"])
            else:
                check(f"upstream_hash:{path}", blob == runtime_blobs[path.removeprefix("runtime/")])

    expected_layers = set(range(config["num_hidden_layers"]))
    actual_layers = set()
    expert_keys = Counter()
    dsa_keys = []
    layer_names: dict[int, set] = {i: set() for i in expected_layers}
    for name in weight_map:
        match = re.match(r"language_model\.model\.layers\.(\d+)\.(.*)", name)
        if match:
            layer = int(match[1])
            actual_layers.add(layer)
            layer_names.setdefault(layer, set()).add(match[2])
        expert = re.fullmatch(
            r"language_model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)"
            r"\.w([123])\.weight_(packed|scale)", name)
        if expert:
            expert_keys[(int(expert[1]), int(expert[2]))] += 1
        if any(term in name.lower() for term in ("indexer", "dsa", "index_q", "index_k")):
            dsa_keys.append(name)
    check("indexed_text_layers", actual_layers == expected_layers)
    for row in layers:
        i = row["code_index"]
        names = layer_names[i]
        attention_marker = "self_attn.q_proj.weight" if row["attention"] == "KDA" else "self_attn.q_b_proj.weight"
        ffn_marker = "mlp.gate_proj.weight" if row["ffn"] == "dense" else "block_sparse_moe.gate.weight"
        check(f"layer_{i}_module_markers", attention_marker in names and ffn_marker in names)
        check(f"layer_{i}_ffn_exclusive", not (
            "mlp.gate_proj.weight" in names and "block_sparse_moe.gate.weight" in names))
    expected_experts = {(row["code_index"], e) for row in layers if row["ffn"] == "MoE"
                        for e in range(config["num_experts"])}
    check("all_experts_have_three_packed_and_scale_pairs",
          set(expert_keys) == expected_experts and set(expert_keys.values()) == {6})

    expected_shards = set(weight_map.values())
    received_shards = set()
    seen_names = set()
    bytes_by_component = Counter()
    bytes_by_dtype = Counter()
    tensor_counts = Counter()
    mismatches = []
    samples = {}
    a_log_shapes = Counter()
    widths = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "I8": 1,
              "I32": 4, "I64": 8, "F8_E4M3": 1, "F8_E8M0": 1}
    for record in manifest["files"]:
        if record.get("scope") != "header_only_not_weight_payload":
            continue
        shard = Path(record["path"]).name.removesuffix(".header")
        received_shards.add(shard)
        raw = evidence.path(record["path"]).read_bytes()
        size = struct.unpack("<Q", raw[:8])[0]
        check(f"{shard}_header_length", len(raw) == size + 8)
        header = json.loads(raw[8:])
        offsets = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            offsets.append((start, end))
            if name in seen_names or weight_map.get(name) != shard:
                mismatches.append({"name": name, "reason": "index_or_duplicate"})
            seen_names.add(name)
            shape, dtype = tensor["shape"], tensor["dtype"]
            width = widths.get(dtype)
            if width is None or end - start != math.prod(shape) * width:
                mismatches.append({"name": name, "reason": "byte_size_or_unknown_dtype"})
            bytes_by_component[name.split(".")[0]] += end - start
            bytes_by_dtype[dtype] += end - start
            tensor_counts[dtype] += 1
            if name.endswith("self_attn.A_log"):
                a_log_shapes[str(shape)] += 1
            if re.search(r"\.layers\.(0|1|3)\.", name) and (
                ".experts." not in name or ".experts.0." in name
            ) or name in {"language_model.lm_head.weight", "language_model.model.embed_tokens.weight"}:
                samples[name] = {"shape": shape, "storage_dtype": dtype, "bytes": end - start}
            expert = re.fullmatch(
                r"language_model\.model\.layers\.\d+\.block_sparse_moe\.experts\.\d+"
                r"\.w([123])\.weight_(packed|scale)", name)
            if expert:
                latent, inter = config["routed_expert_hidden_size"], config["moe_intermediate_size"]
                rows, cols = (latent, inter) if expert[1] == "2" else (inter, latent)
                divisor = 2 if expert[2] == "packed" else 32
                if shape != [rows, cols // divisor] or dtype != "U8":
                    mismatches.append({"name": name, "reason": "expert_storage_shape",
                                       "observed": shape, "expected": [rows, cols // divisor]})
            elif name.startswith("language_model."):
                observed_nonexpert.add(name)
                expected = expected_nonexpert.get(name)
                if name.endswith("self_attn.A_log") and shape != expected:
                    storage_shape_differences.append({
                        "name": name, "logical_shape": expected, "storage_shape": shape,
                        "interpretation": "vLLM nvidia/kda.py:a_log_weight_loader narrows to local head count; HF direct loading not verified",
                    })
                    if expected is None or len(shape) != 1 or shape[0] < expected[0]:
                        mismatches.append({"name": name, "reason": "invalid_A_log_storage"})
                elif shape != expected:
                    mismatches.append({"name": name, "reason": "nonexpert_shape",
                                       "observed": shape, "expected": expected})
        offsets.sort()
        contiguous = bool(offsets) and offsets[0][0] == 0 and all(
            a[1] == b[0] for a, b in zip(offsets, offsets[1:]))
        check(f"{shard}_contiguous_offsets", contiguous)
        check(f"{shard}_advertised_file_size", bool(offsets) and
              offsets[-1][1] + len(raw) == model_files[shard]["size"])
    check("all_shard_headers_present", received_shards == expected_shards,
          received=len(received_shards), expected=len(expected_shards))
    check("all_nonexpert_text_weights_identified", observed_nonexpert == set(expected_nonexpert),
          observed=len(observed_nonexpert), expected=len(expected_nonexpert))
    check("header_names_equal_weight_index", seen_names == set(weight_map),
          header_count=len(seen_names), index_count=len(weight_map))
    check("header_internal_shapes_and_index_consistent", not mismatches,
          mismatch_count=len(mismatches))
    check("stored_tensor_bytes_equal_index_total", sum(bytes_by_component.values()) == index["metadata"]["total_size"])

    # Parse source structure only. Do not import or execute downloaded code.
    symbols = []
    for name in ("configuration_kimi_k3.py", "modeling_kimi_k3.py", "modeling_kimi_linear.py"):
        tree = ast.parse(evidence.path(f"model/{name}").read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                symbols.append({"file": name, "symbol": node.name,
                                "line": node.lineno, "end_line": node.end_lineno})

    summary = {
        "model_commit": manifest["model_commit"],
        "manifest_sha256": hashlib.sha256(evidence.manifest_path.read_bytes()).hexdigest(),
        "counts": dict(Counter(f"{r['attention']}+{r['ffn']}" for r in layers)),
        "indexed_tensors": len(weight_map), "expert_instances": len(expert_keys),
        "dsa_named_weight_keys": dsa_keys, "a_log_storage_shapes": dict(a_log_shapes),
        "storage_shape_differences": storage_shape_differences,
        "stored_tensor_bytes_by_component": dict(bytes_by_component),
        "stored_tensor_bytes_by_dtype": dict(bytes_by_dtype),
        "tensor_count_by_dtype": dict(tensor_counts),
        "capacity_scope": "Checkpoint tensors only; not runtime residency, cache or workspace",
        "mismatches": mismatches, "checks": checks,
        "runtime_execution_verified": False, "complete_semantic_operator_audit": False,
    }
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in (("audit.json", summary), ("parameters.json", config),
                        ("tensor_samples.json", samples), ("source_symbols.json", symbols)):
        (destination / name).write_bytes(json_bytes(value))
    with (destination / "layers.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(layers[0]))
        writer.writeheader()
        writer.writerows(layers)
    print(json.dumps({key: value for key, value in summary.items() if key not in
                      {"checks", "storage_shape_differences"}}, indent=2))
    print(f"STORAGE/LOGICAL SHAPE DIFFERENCES {len(storage_shape_differences)}")
    print(f"CHECKS {sum(x['passed'] for x in checks)}/{len(checks)}")
    if not all(item["passed"] for item in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--report-directory", required=True)
    parser.add_argument("--sources-root", type=Path, help="Read sources/ using the original receipt")
    args = parser.parse_args()
    inspect(Path(args.directory), Path(args.report_directory).resolve(), args.sources_root)
