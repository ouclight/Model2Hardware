"""F06-I02: charge only unused bytes inside the single request's blocks."""

from model2hardware.base_weights import BaseWeights
from model2hardware.contracts import Evidence, Metric, Storage, WorkloadIR
from model2hardware.hybrid_conditions import HYBRID_MANIFEST_SHA256
from model2hardware.hybrid_layout import active_states, plan
from model2hardware.mla_cache import MLACachePlan
from model2hardware.runtime_profile import HYBRID_SPEC

FORMULA_VERSION = "m2-resource-12-hybrid-capacity"
FORMULA = HYBRID_SPEC + "#3-请求容量和池级说明"


def apply_hybrid_capacity(
    ir: WorkloadIR,
    base: BaseWeights,
    cache: MLACachePlan | None,
    extras: dict[str, set[str]],
    notes: dict[str, str],
) -> str:
    """Reconcile post-update payloads before registering any stage-only storage."""
    base.profile.validate()
    phase = base.phase
    if (
        not base.profile.is_hybrid
        or cache is None
        or cache.profile != base.profile
        or type(cache.history) is not int
        or cache.history < 0
        or [node.id for node in ir.nodes if node.kind == "phase"] != [phase]
    ):
        raise ValueError("missing v6 hybrid prerequisites")
    rows = active_states(ir, base.config, phase, cache.history)
    kda = [r["layer"] for r in rows if r["state"] == "recurrent"]
    mla = [r["layer"] for r in rows if r["state"] == "latent_kv"]
    if mla != [*range(3, 92, 4), 92] or cache.roots != tuple(
        f"{phase}.layer.{i:03d}.attention" for i in mla
    ):
        raise ValueError("unexpected K3 hybrid groups")
    tokens = cache.history + 1
    case = plan(tokens, kda, mla)
    active = sum(row["active_bytes"] for row in rows)
    blocks = case["request_blocks"]
    block = case["block_bytes"]
    parts = (
        ("kda_padding", case["kda_padding_bytes"], "KDA 页内填充 69 × (6635520 − 6512640)"),
        ("unused_layers", case["unused_layer_bytes"], "KDA 组内空位 3 × 6635520"),
        ("mla_tail", case["mla_tail_bytes"], f"MLA 尾页 27648 × ({blocks - 3} × 5760 − {tokens})"),
    )
    if (
        case["manager_block_tokens"] != 5760
        or block != 159252480
        or active != case["active_bytes"]
        or active + sum(value for _, value, _ in parts) != blocks * block
    ):
        raise ValueError("hybrid request bytes do not reconcile")
    additions = [
        Storage(
            id=f"{phase}.hybrid.{name}",
            category="persistent_state",
            capacity=Metric(
                value=value,
                unit="B",
                status="known",
                reason=None,
                known_subtotal=None,
                formula_ref=FORMULA,
                evidence=Evidence(
                    status="conditional",
                    reference=FORMULA,
                    explanation=f"{label} = {value} B。",
                    assumptions=[
                        f"F06 条件 SHA-256={HYBRID_MANIFEST_SHA256}",
                        "仅计请求块内余量，活动状态按原存储去重。",
                    ],
                ),
            ),
        )
        for name, value, label in parts
    ]
    ids = {item.id for item in additions}
    owned = {sid for group in extras.values() for sid in group}
    if (
        ids.intersection(notes)
        or ids.intersection(s.id for s in ir.storages)
        or ids.intersection(t.storage_id for t in ir.tensors)
        or owned.intersection(ids | {row["storage_id"] for row in rows})
    ):
        raise ValueError("conflicting hybrid storage ownership")
    ir.storages.extend(additions)
    extras.setdefault(phase, set()).update(ids)
    notes.update({s.id: s.capacity.evidence.explanation for s in additions})
    notes[additions[0].id] += f" 有效状态 {active} B 加三项余量共 {blocks} 块，{blocks * block} B。"
    return (
        f"共享池 ID 0 保留一个 null 块 {block} B，不计入请求。容纳请求至少需 {blocks + 1} 块"
        f"共 {(blocks + 1) * block} B，含保留块。整池块数和容量未知。"
    )
