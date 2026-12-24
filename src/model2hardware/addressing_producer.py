"""F06-I03: one effective row of dynamic addressing metadata, producers only."""

from model2hardware.contracts import Evidence, GraphNode, Metric, Tensor
from model2hardware.hybrid_conditions import HYBRID_MANIFEST_SHA256
from model2hardware.hybrid_layout import Row
from model2hardware.mla_cache import MLACachePlan
from model2hardware.runtime_profile import HYBRID_SPEC

FORMULA_VERSION = "m2-resource-13-addressing-producer"
FORMULA = HYBRID_SPEC + "#4-每步有效行动态字段"
LABEL = "有效行位置、长度、块表和槽位生成（部分核算）"
REASON = "仅计有效行动态字段。持久表更新、填充、静态描述符、暂存及其他访问未知。"


def producer_rows(owner: str, blocks: int, groups: int) -> list[Row]:
    if type(groups) is not int or groups != 4 or type(blocks) is not int or blocks < groups:
        raise ValueError("invalid hybrid group or block count")
    rows = []
    for boundary, reads, writes in (
        (
            "prepare_pos_seq_lens",
            {"idx_mapping": 8, "query_start_loc": 8, "num_computed_tokens": 4},
            {"positions": 8, "seq_lens": 4},
        ),
        (
            "gather_block_tables",
            {"idx_mapping": 8, "num_blocks": 4 * groups, "block_tables": 4 * blocks},
            {"input_block_tables": 4 * blocks},
        ),
        (
            "compute_slot_mappings",
            {"idx_mapping": 8, "query_start_loc": 8, "positions": 8, "block_tables": 4 * groups},
            {"slot_mappings": 8 * groups},
        ),
    ):
        for direction, fields in (("read", reads), ("write", writes)):
            for field, size in fields.items():
                rows.append(
                    dict(
                        owner=owner,
                        boundary=boundary,
                        field=field,
                        direction=direction,
                        size_bytes=size,
                        credited_bytes=0,
                    )
                )
    return rows


def compile_producer(
    phase: str,
    cache: MLACachePlan,
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    occupied: set[str],
) -> dict[str, tuple[Metric, Metric]]:
    """Apply only after I02 verified the fixed partition, history and active states."""
    cache.profile.validate()
    module = phase + ".metadata"
    owner = module + ".addressing"
    node = nodes.get(owner)
    control = tensors.get(owner + ".out")
    if (
        not cache.profile.is_hybrid
        or type(cache.history) is not int
        or cache.history < 0
        or owner in occupied
        or node is None
        or node.kind != "operator"
        or node.parent_id != module
        or node.operator != "unexpanded.cache_addressing"
        or node.support != "unsupported"
        or control is None
        or control.producer != owner
        or [t.id for t in tensors.values() if t.producer == owner] != [owner + ".out"]
    ):
        raise ValueError("invalid or occupied hybrid addressing producer")
    inputs = {module + ".position", module + ".length"}
    if {t.id for t in tensors.values() if owner in t.consumers} != {
        i + ".out" for i in inputs
    } or any(
        tensors[i + ".out"].producer != i or tensors[i + ".out"].consumers != [owner]
        for i in inputs
    ):
        raise ValueError("unexpected addressing inputs")
    mla = set(cache.roots)
    roots = {f"{phase}.layer.{i:03d}.attention" for i in range(93)}
    controls = {r + (".cache_append" if r in mla else ".convolution.window") for r in roots}
    if (
        len(mla) != 24
        or not mla <= roots
        or len(control.consumers) != 93
        or set(control.consumers) != controls
        or not controls <= nodes.keys()
    ):
        raise ValueError("unexpected addressing consumers")

    # One block per KDA group plus ceil((history + 1) / 5760) MLA blocks.
    blocks = 4 + cache.history // 5760
    rows = producer_rows(owner, blocks, 4)
    if len(rows) != 14 or len({(r["boundary"], r["direction"], r["field"]) for r in rows}) != 14:
        raise ValueError("invalid producer field coverage")

    def subtotal(direction: str, expected: int, formula: str) -> Metric:
        selected = [r for r in rows if r["direction"] == direction]
        total = sum(r["size_bytes"] for r in selected)
        if total != expected or any(r["credited_bytes"] or r["owner"] != owner for r in selected):
            raise ValueError("unexpected addressing field charges")
        return Metric(
            unit="B",
            status="incomplete",
            value=None,
            known_subtotal=total,
            reason=REASON,
            formula_ref=FORMULA,
            evidence=Evidence(
                reference=FORMULA,
                status="conditional",
                explanation=(
                    f"位置与长度、块表收集、槽位生成合计 {formula} = {total} B/步。{REASON}"
                ),
                assumptions=[
                    f"F06 条件 SHA-256={HYBRID_MANIFEST_SHA256}",
                    f"单有效行，4 组共 {blocks} 个有效块。保留块不参与寻址，消费端另计。",
                    *(f"{r['boundary']}.{r['field']} = {r['size_bytes']} B" for r in selected),
                ],
            ),
        )

    read = subtotal("read", 84 + 4 * blocks, f"20 + (8 + 16 + 4 × {blocks}) + 40")
    write = subtotal("write", 44 + 4 * blocks, f"12 + 4 × {blocks} + 32")
    node.label = LABEL
    for evidence in node.evidence:
        if evidence.explanation == node.unsupported_reason:
            evidence.explanation = REASON
    node.unsupported_reason = REASON
    return {owner: (read, write)}
