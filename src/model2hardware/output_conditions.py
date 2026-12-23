"""Static output-chain checks shared by the v3 audit and v4 product."""

import math
from collections import defaultdict
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import NodeMetric, WorkloadIR
from model2hardware.resource_rules import OperatorSpec

H = 7168
V = 163840
BLOCK = 1024
EPS = 1e-5


def check_output(
    ir: WorkloadIR,
    phase: str,
    checkpoint: Checkpoint,
    metrics: list[NodeMetric] | None,
    *,
    specs: dict[str, OperatorSpec] | None = None,
    passthrough: bool = False,
) -> list[dict[str, Any]]:
    prefix = phase + "."
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    norm = "output.final_norm."
    head = "lm_head.projection"
    post = "logits_processing.unexpanded"
    sample = "sampling.argmax"
    x = "final_attnres.cast_back.out"
    chain = {
        norm + "square": ("multiply", H, [x]),
        norm + "reduce": ("reduce_mean", 1, [norm + "square.out"]),
        norm + "epsilon": ("add_scalar", 1, [norm + "reduce.out"]),
        norm + "rsqrt": ("rsqrt", 1, [norm + "epsilon.out"]),
        norm + "normalize": ("multiply", H, [x, norm + "rsqrt.out"]),
        norm + "affine": ("multiply", H, [norm + "normalize.out", norm + "weight"]),
        head: ("matmul", V, [norm + "affine.out", head + ".weight"]),
        post: ("identity" if passthrough else "unexpanded.logits_processing", V, [head + ".out"]),
        sample: ("argmax", 0, [post + ".out"]),
    }
    roots = tuple(prefix + s + "." for s in ("output", "lm_head", "logits_processing", "sampling"))
    if len(nodes) != len(ir.nodes) or len(tensors) != len(ir.tensors):
        raise ValueError("duplicate IR member")
    for root in (*roots, prefix + "output.final_norm."):
        module = nodes.get(root[:-1])
        if (
            module is None
            or module.kind != "module"
            or module.parent_id != root[:-1].rsplit(".", 1)[0]
        ):
            raise ValueError("unexpected output parent: " + root)
    if {k for k, n in nodes.items() if k.startswith(roots) and n.kind == "operator"} != {
        prefix + s for s in chain
    }:
        raise ValueError("output coverage mismatch")
    inputs: dict[str, list[str]] = defaultdict(list)
    for t in ir.tensors:
        for u in t.consumers:
            if u.startswith(roots):
                inputs[u].append(t.id)
    uses: dict[str, list[str]] = defaultdict(list)
    for name, (_, _, args) in chain.items():
        for a in args:
            uses[a].append(prefix + name)
    for key in [*uses, sample + ".out"]:
        if prefix + key not in tensors or sorted(tensors[prefix + key].consumers) != sorted(
            uses[key]
        ):
            raise ValueError("output consumer mismatch: " + key)
    source = tensors[prefix + x]
    if (
        source.shape.value != [1, 1, H]
        or source.producer != prefix + x[:-4]
        or source.role != "intermediate"
    ):
        raise ValueError("unexpected AttnRes boundary")
    weights = {}
    for leaf, key, name, header_shape in (
        (norm + "affine", norm + "weight", "language_model.model.norm.weight", (H,)),
        (head, head + ".weight", "language_model.lm_head.weight", (V, H)),
    ):
        entry = checkpoint.entries.get(name)
        if entry is None or entry.header not in checkpoint.files:
            raise ValueError("missing output header: " + name)
        w = tensors[prefix + key]
        if (
            entry.name != name
            or entry.shape != header_shape
            or entry.dtype != "BF16"
            or entry.nbytes != math.prod(header_shape) * 2
            or w.producer is not None
            or w.role != "weight"
            or w.shape.value != list(reversed(header_shape))
        ):
            raise ValueError("output parameter mismatch: " + key)
        weights[leaf] = (name, entry.nbytes, checkpoint.files[entry.header].sha256)
    if metrics is None and specs is None:
        raise ValueError("output checks need semantic counts or operand specs")
    if metrics is not None:
        counts = {
            (prefix + head, "macs"): H * V,
            (prefix + head, "flops"): 2 * H * V,
            (prefix + sample, "special_operations"): V - 1,
        }
        for m in metrics:
            k = (m.node_id, m.name)
            if k in counts:
                if m.metric.status != "known" or m.metric.value != counts.pop(k):
                    raise ValueError("semantic count mismatch")
        if counts:
            raise ValueError("missing semantic counts")
    rows = []
    for name, (operator, width, args) in chain.items():
        key = prefix + name
        node = nodes[key]
        out = tensors[key + ".out"]
        support = "unsupported" if name == post and not passthrough else "represented"
        shape = [1, 1, width] if width else [1, 1]
        if (
            node.parent_id != key.rsplit(".", 1)[0]
            or node.operator != operator
            or (name == norm + "epsilon" and node.label != f"归约值 + eps={EPS}")
            or node.support != support
            or sorted(inputs[key]) != sorted(prefix + a for a in args)
            or out.producer != key
            or out.shape.value != shape
            or out.role != ("output" if name in (post, sample) else "intermediate")
        ):
            raise ValueError("output operator mismatch: " + name)
        if specs is not None:
            expected = OperatorSpec(
                tuple(prefix + a for a in args),
                key + ".out",
                contraction="abk,kn->abn" if name == head else None,
                reduction_axes=(-1,) if name in (sample, norm + "reduce") else None,
                parameter_independent=name == norm + "epsilon",
            )
            if specs.get(key) != expected:
                raise ValueError("output operand mismatch: " + name)
        param, size, digest = weights.get(name, (None, None, None))
        rows.append(
            dict(
                node=key,
                operator=operator,
                support=support,
                shape="x".join(map(str, shape)),
                weight=param,
                checkpoint_bytes=size,
                header_sha256=digest,
            )
        )
    return rows
