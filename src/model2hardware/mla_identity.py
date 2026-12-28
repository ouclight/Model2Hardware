"""F08-I03. Resolve NoPE identity boundaries after cache and addressing validation."""

from model2hardware.addressing_consumer import verify_metric
from model2hardware.contracts import Evidence, GraphNode, Metric, Tensor
from model2hardware.mla_cache import MLACachePlan
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_profile import COUNTS_SPEC, CountsProfile

FORMULA_VERSION = "m2-resource-19-mla-format"
FORMATS = {
    "query_format": ("q_concat", "qk", [1, 1, 96, 576], "查询"),
    "cache_format": ("kv_concat", "cache_append", [1, 1, 576], "缓存插入"),
}
CACHE = (
    "已读含当前行的有效 KV，V 复用同一份数据，另计页号和长度。"
    "scale 加载是否消除、额外访问及位置、掩码与索引运算未知。"
)
ADDRESS = (
    "已计有效行字段读写，长度加法归 length。93 条控制边涉及 224 条有效字段记录，"
    "消费端读取归 KDA 和 MLA。页号、槽位及索引扩展操作数未知，"
    "持久表更新、额外填充、暂存及静态描述符未计。"
)


def check_identity(root: str, name: str, tensors: dict[str, Tensor], spec: OperatorSpec) -> None:
    source, user, shape, _ = FORMATS[name]
    key = root + "." + name
    parent = root + "." + source
    before, after = tensors[parent + ".out"], tensors[key + ".out"]
    if (
        spec != OperatorSpec((before.id,), after.id)
        or before.producer != parent
        or before.consumers != [key]
        or after.producer != key
        or after.consumers != [root + "." + user]
        or any(
            t.shape.value != shape
            or t.storage_dtype.value not in (None, "BF16")
            or t.compute_dtype.value not in (None, "BF16")
            or t.storage_id != t.id + ".storage"
            for t in (before, after)
        )
    ):
        raise ValueError("invalid BF16 MLA identity: " + key)


def apply_mla_identities(
    phase: str,
    plan: MLACachePlan,
    nope: bool,
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    specs: dict[str, OperatorSpec],
    regions: dict[str, tuple[Metric, Metric]],
) -> None:
    """F03 checked topology, F06 reconciled consumer ownership, F07 checked aliases."""
    settings = dict(plan.profile.settings)
    if (
        not isinstance(plan.profile.activation, CountsProfile)
        or nope is not True
        or settings.get("model_dtype") != "bfloat16"
        or settings.get("cache_dtype") != "bfloat16"
        or settings.get("mla_attention_backend") != "TRITON_MLA"
        or len(plan.roots) != 24
        or len(set(plan.roots)) != 24
    ):
        raise ValueError("expected v8 NoPE BF16 Triton MLA")
    n = plan.history + 1
    pages = (n + 5759) // 5760
    addr = phase + ".metadata.addressing"
    targets = {addr: "cache_addressing"}
    for root in plan.roots:
        for name in (*FORMATS, "cache_read"):
            targets[root + "." + name] = name
    if {key for key, node in nodes.items() if node.support == "unsupported"} != targets.keys():
        raise ValueError("unexpected remaining MLA boundaries")
    for key, name in targets.items():
        if nodes[key].operator != "unexpanded." + name:
            raise ValueError("unexpected MLA operator: " + key)
        read, write = regions[key]
        if name in FORMATS:
            check_identity(key.rsplit(".", 1)[0], name, tensors, specs[key])
            verify_metric(read, 0)
            verify_metric(write, 0)
        elif key == addr:
            verify_metric(read, 96 + 4 * pages, partial=True)
            verify_metric(write, 56 + 4 * pages, partial=True)
        else:
            verify_metric(read, 1152 * n + 4 * pages + 4, partial=True)
            verify_metric(write, 0)

    for key, name in targets.items():
        node = nodes[key]
        if name in FORMATS:
            source, _, _, label = FORMATS[name]
            node.operator = "identity"
            node.support = "represented"
            node.unsupported_reason = None
            node.label = label + " · BF16 同型透传"
            note = (
                f"{source} 后无独立转换、读写或额外驻留对象。"
                "拼接、查询读取及当前槽写入由原节点计费。"
            )
        elif key == addr:
            node.label = "有效行寻址（部分核算）"
            node.unsupported_reason = ADDRESS
            note = (
                f"{ADDRESS} 生产端读写小计 {96 + 4 * pages}/{56 + 4 * pages} B，"
                f"消费端 {744 + 24 * (4 * pages + 4)} B 不重复计入。"
            )
        else:
            node.label = "有效 KV 读取（寻址未展开）"
            node.unsupported_reason = CACHE
            note = f"{CACHE} 本层 {n} 行、{pages} 页，读取小计 {1152 * n + 4 * pages + 4} B。"
        node.evidence = [
            Evidence(
                status="conditional",
                reference=COUNTS_SPEC + "#32-mla-与寻址",
                explanation=note,
                assumptions=["单步 Decode，Triton MLA，BF16，NoPE，无 FP8，当前槽有效。"],
            )
        ]
