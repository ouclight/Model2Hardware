"""Shared F04 evidence checks for the original audit and the selected I02 path."""

import ast
from collections import defaultdict

from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.contracts import WorkloadIR

EPS = 1e-5
FULL = (1, 1, 96, 128)
REDUCED = (1, 1, 96, 1)
# Operator, output shape and direct consumers relative to the attention module.
CHAIN = {
    "output_gate_heads": ("reshape", FULL, ("output_sigmoid",)),
    "output_sigmoid": ("sigmoid", FULL, ("output_gated",)),
    "output_norm.square": ("multiply", FULL, ("output_norm.reduce",)),
    "output_norm.reduce": ("reduce_mean", REDUCED, ("output_norm.epsilon",)),
    "output_norm.epsilon": ("add_scalar", REDUCED, ("output_norm.rsqrt",)),
    "output_norm.rsqrt": ("rsqrt", REDUCED, ("output_norm.normalize",)),
    "output_norm.normalize": ("multiply", FULL, ("output_norm.affine",)),
    "output_norm.affine": ("multiply", FULL, ("output_gated",)),
    "output_gated": ("multiply", FULL, ("flatten",)),
}


def check_epsilon(source: bytes) -> None:
    """Distinguish the class default from the overridden helper default without imports."""
    cls = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "FusedRMSNormGated"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    args = methods["__init__"].args
    defaults = dict(
        zip([a.arg for a in args.args[-len(args.defaults) :]], args.defaults, strict=True)
    )
    calls = [
        n
        for n in ast.walk(methods["forward_cuda"])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "rms_norm_gated"
    ]
    if (
        ast.literal_eval(defaults["eps"]) != EPS
        or len(calls) != 1
        or not any(k.arg == "eps" and ast.unparse(k.value) == "self.eps" for k in calls[0].keywords)
    ):
        raise ValueError("unexpected gated Norm epsilon path")


def check_graph(ir: WorkloadIR, roots: list[str], *, selected: bool = False) -> None:
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    inputs: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        for c in t.consumers:
            inputs[c].add(t.id)
    if {key.removesuffix(".output_gated") for key in nodes if key.endswith(".output_gated")} != set(
        roots
    ):
        raise ValueError("gated Norm layer coverage")
    norm_parents = {root + ".output_norm" for root in roots}
    if {n.id for n in ir.nodes if n.parent_id in norm_parents} != {
        root + "." + name for root in roots for name in CHAIN if name.startswith("output_norm.")
    }:
        raise ValueError("gated Norm subtree coverage")
    for root in roots:
        prefix = root + "."
        expected: dict[str, set[str]] = defaultdict(set)
        boundaries = {
            "recurrence.cast_back.out": (FULL, ("output_norm.square", "output_norm.normalize")),
            "g_proj.out": ((1, 1, 12288), ("output_gate_heads",)),
            "output_norm.weight": ((128,), ("output_norm.affine",)),
        }
        for name, (op, shape, consumers) in CHAIN.items():
            node = nodes.get(prefix + name)
            if node is None or node.kind != "operator":
                raise ValueError("missing gated Norm operator: " + prefix + name)
            parent = root + ".output_norm" if name.startswith("output_norm.") else root
            status = (
                "unsupported" if not selected and name == "output_norm.epsilon" else "represented"
            )
            if node.parent_id != parent or node.operator != op or node.support != status:
                raise ValueError("gated Norm operator mismatch: " + node.id)
            boundaries[name + ".out"] = (shape, consumers)
        for suffix, (dims, users) in boundaries.items():
            key = prefix + suffix
            tensor = tensors.get(key)
            producer = key.removesuffix(".out") if suffix.endswith(".out") else None
            targets = [prefix + c for c in users]
            if (
                tensor is None
                or tensor.producer != producer
                or tensor.shape.value != list(dims)
                or sorted(tensor.consumers) != sorted(targets)
            ):
                raise ValueError("gated Norm tensor mismatch: " + key)
            for target in targets:
                expected[target].add(key)
        for target, ids in expected.items():
            if inputs[target] != ids:
                raise ValueError("unexpected gated Norm operand: " + target)


def norm_weight(checkpoint: Checkpoint, layer: int) -> WeightEntry:
    name = f"language_model.model.layers.{layer}.self_attn.o_norm.weight"
    entry = checkpoint.entries.get(name)
    if entry is None or (entry.name, entry.dtype, entry.shape, entry.nbytes) != (
        name,
        "F32",
        (128,),
        512,
    ):
        raise ValueError("unexpected output Norm weight: " + name)
    return entry
