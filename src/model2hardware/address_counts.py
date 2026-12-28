"""F09: logical addresses after the F06 credits and F08 NoPE checks."""

from model2hardware.contracts import Evidence, GraphNode, Tensor
from model2hardware.mla_cache import MLACachePlan
from model2hardware.resource_rules import Counts, OperatorSpec
from model2hardware.runtime_profile import ADDRESS_SPEC, AddressProfile


def address_counts(history: int) -> tuple[Counts, Counts]:
    if type(history) is not int or history < 0:
        raise ValueError("invalid active history")
    n = history + 1
    return (
        Counts(
            0,
            0,
            16,
            "F-C-SLOT-1",
            "4 组各一次整除、取余、槽位乘和加，共 16 次。KDA 另用第 0 列状态索引。"
            "长度加法归 length，控制判断及填充不计。",
        ),
        Counts(
            0,
            0,
            6 * n,
            "F-C-PAGE-1",
            f"{n} 个有效位置（含当前行），每行整除、取余、页号 INT32 转 INT64、"
            f"两次步长乘、偏移加，共 {6 * n} 次。按段尾掩码排除无效行，V 复用，头组不重复计。",
        ),
    )


def resolve_addresses(
    phase: str,
    cache: MLACachePlan,
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    specs: dict[str, OperatorSpec],
) -> dict[str, Counts]:
    """Called after apply_mla_identities validated all 25 existing byte credits."""
    cache.profile.validate()
    if not isinstance(cache.profile.activation, AddressProfile):
        raise ValueError("requires explicit address profile")
    producer, reader = address_counts(cache.history)
    meta = phase + ".metadata."
    owner = meta + "addressing"
    counts = {owner: producer, **{root + ".cache_read": reader for root in cache.roots}}
    if len(counts) != 25 or set(counts) != {
        n.id for n in nodes.values() if n.support == "unsupported"
    }:
        raise ValueError("unexpected addressing coverage")
    inputs = (meta + "position.out", meta + "length.out")
    if (
        specs.get(owner) != OperatorSpec(inputs, owner + ".out")
        or any(tensors[k].shape.value != [1] for k in (*inputs, owner + ".out"))
        or nodes[meta + "position"].operator != "identity"
        or nodes[meta + "length"].operator != "add_scalar"
        or specs[meta + "length"]
        != OperatorSpec((meta + "history.out",), meta + "length.out", integer=True)
    ):
        raise ValueError("invalid position or length")
    shape = [1, cache.history + 1, 576]
    for root in cache.roots:
        key = root + ".cache_read"
        before, after = tensors[root + ".cache_append.out"], tensors[key + ".out"]
        if (
            specs.get(key) != OperatorSpec((before.id,), after.id)
            or before.producer != root + ".cache_append"
            or key not in before.consumers
            or after.producer != key
            or sorted(after.consumers) != [root + ".latent_values", root + ".qk"]
            or any(
                t.shape.value != shape or t.storage_dtype.value not in (None, "BF16")
                for t in (before, after)
            )
        ):
            raise ValueError("invalid active KV read: " + key)
    for key, item in counts.items():
        node = nodes[key]
        node.operator = "active_slot_mapping" if key == owner else "paged_kv_read"
        node.label = "有效行块表与槽位生成" if key == owner else "分页 KV 读取（含当前行）"
        node.support = "represented"
        node.unsupported_reason = None
        node.evidence = [
            Evidence(
                status="conditional",
                reference=ADDRESS_SPEC,
                explanation=item.note,
                assumptions=[
                    "单真实行、CP=1、有效页，MLA 页长 5760，无滑窗或共享。"
                    "逻辑寻址次数不代表指令数。额外访问和驻留仍未知。"
                ],
            )
        ]
    return counts
