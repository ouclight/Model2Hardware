"""Read-only fixed K3 routing checks shared by F04-B and the I03 adapter."""

import math
from collections import defaultdict
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import WorkloadIR

# The projection produces the input row outside this fused region.
FUSED_CHAIN: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "sigmoid": ("sigmoid", 896, ("projection.out",)),
    "corrected": ("add", 896, ("sigmoid.out", "correction_bias")),
    "topk": ("topk_indices", 16, ("corrected.out",)),
    "gather": ("gather", 16, ("sigmoid.out", "topk.out")),
    "sum": ("reduce_sum", 1, ("gather.out",)),
    "epsilon": ("add_scalar", 1, ("sum.out",)),
    "renormalize": ("divide", 16, ("gather.out", "epsilon.out")),
    "scale": ("scale", 16, ("renormalize.out",)),
    "runtime_routing": (
        "identity",
        16,
        ("scale.out",),
    ),
}


def routing_case(text_config: dict[str, Any]) -> dict[str, Any]:
    # Reuse C16/C17 bindings without importing the developer audits at CLI startup.
    from model2hardware.router_analysis import biased_sigmoid_method
    from model2hardware.routing_analysis import bind_config

    config = bind_config(text_config)
    params = config["parameters"]
    if (
        text_config.get("hidden_size") != 7168
        or text_config.get("topk_method") != "noaux_tc"
        or any(
            type(params[k]) is not int
            for k in ("num_experts", "num_experts_per_token", "num_expert_group", "topk_group")
        )
        or type(params["routed_scaling_factor"]) not in (int, float)
        or config["layer_indices"] != list(range(1, 93))
        or params["num_experts"] != 896
        or params["num_experts_per_token"] != 16
        or params["use_grouped_topk"] is not True
        or params["num_expert_group"] != 1
        or params["topk_group"] != 1
        or params["moe_router_activation_func"] != "sigmoid"
        or params["moe_renormalize"] is not True
        or params["routed_scaling_factor"] != 1.0
        or biased_sigmoid_method(1, True) == biased_sigmoid_method(None, True)
    ):
        raise ValueError("outside C17 single group K3 case")
    return config


def check_layers(
    ir: WorkloadIR, phase: str, checkpoint: Checkpoint, indices: list[int], *, fused: bool = False
) -> list[dict[str, Any]]:
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    inputs: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    for member in ir.nodes:
        if member.parent_id:
            children[member.parent_id].add(member.id)
    for tensor in ir.tensors:
        for user in tensor.consumers:
            inputs[user].add(tensor.id)
    roots = [f"{phase}.layer.{i:03d}.ffn.router" for i in indices]
    if {n for n in nodes if n.endswith(".ffn.router")} != set(roots):
        raise ValueError("router coverage mismatch")
    chain = {"projection": ("matmul", 896, ("projection.weight",)), **FUSED_CHAIN}
    if not fused:
        chain["runtime_routing"] = ("unexpanded.runtime_routing", 16, ("scale.out",))
    rows = []
    for i, root in zip(indices, roots, strict=True):
        gate = f"language_model.model.layers.{i}.block_sparse_moe.gate."
        row: dict[str, Any] = {"layer": i, "router": root}
        for name, key, dtype, shape, logical in (
            ("weight", "projection.weight", "BF16", (896, 7168), [7168, 896]),
            ("e_score_correction_bias", "correction_bias", "F32", (896,), [896]),
        ):
            entry = checkpoint.entries.get(gate + name)
            t = tensors.get(root + "." + key)
            if (
                entry is None
                or t is None
                or entry.header not in checkpoint.files
                or entry.name != gate + name
                or entry.shape != shape
                or entry.dtype != dtype
                or entry.nbytes != math.prod(shape) * (2 if dtype == "BF16" else 4)
                or t.role != "weight"
                or t.producer is not None
                or t.shape.value != logical
            ):
                raise ValueError("gate parameter mismatch: " + root)
            row[name] = entry.name
            row[name + "_header_sha256"] = checkpoint.files[entry.header].sha256
        if children[root] != {root + "." + leaf for leaf in chain}:
            raise ValueError("unexpected router children: " + root)
        expected_users: dict[str, set[str]] = defaultdict(set)
        for leaf, (op, width, args) in chain.items():
            key = root + "." + leaf
            node = nodes.get(key)
            out = tensors.get(key + ".out")
            for a in args:
                expected_users[root + "." + a].add(key)
            required = {root + "." + a for a in args}
            if leaf == "projection":
                external = inputs[key] - required
                if (
                    len(external) != 1
                    or tensors[next(iter(external))].shape.value != [1, 1, 7168]
                    or not external.issubset(
                        inputs[root.removesuffix("router") + "routed_down_proj"]
                    )
                ):
                    raise ValueError("gate input mismatch: " + root)
                required.update(external)
            support = "unsupported" if not fused and leaf == "runtime_routing" else "represented"
            if (
                node is None
                or node.kind != "operator"
                or out is None
                or node.parent_id != root
                or node.operator != op
                or node.support != support
                or inputs[key] != required
                or out.shape.value != [1, 1, width]
                or out.producer != key
            ):
                raise ValueError("router operator mismatch: " + key)
        experts = root.removesuffix("router") + "selected_experts."
        expected_users[root + ".topk.out"].update(
            {
                experts + n
                for n in ("dispatch", "gate_gather", "up_gather", "down_gather", "combine")
            }
        )
        expected_users[root + ".runtime_routing.out"].add(experts + "weight_view")
        if any(sorted(tensors[k].consumers) != sorted(v) for k, v in expected_users.items()):
            raise ValueError("router consumer mismatch: " + root)
        rows.append(row)
    return rows
