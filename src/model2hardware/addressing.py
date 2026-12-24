"""F06-C: verify old index credits and isolate active-row addressing traffic."""

from pathlib import Path

from model2hardware.addressing_consumer import consumer_rows as consumer_rows
from model2hardware.addressing_producer import producer_rows as producer_rows
from model2hardware.cache_state import Row
from model2hardware.contracts import Artifact, Metric
from model2hardware.hybrid_pool import audit as pool_audit
from model2hardware.linear_path_sources import addressing_sources

SCOPE = "docs/M2_F06_CACHE_STATE_SPEC.md#7-f06-c-状态复制与寻址边界"


def audit(artifact: Artifact, root: Path = Path("sources")) -> Row:
    receipt = addressing_sources(root)
    pool = pool_audit(artifact, root)
    case = pool["case"]
    phase = artifact.scenario.id + ".decode"
    owner = phase + ".metadata.addressing"
    (control,) = (t for t in artifact.ir.tensors if t.id == owner + ".out")
    if control.producer != owner or not any(
        n.id == owner and n.operator == "unexpanded.cache_addressing" and n.support == "unsupported"
        for n in artifact.ir.nodes
    ):
        raise ValueError("unexpected addressing operator")
    assert artifact.analysis is not None
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric
        for m in artifact.analysis.metrics
        if m.name in ("logical_read", "logical_write")
    }
    producers = producer_rows(owner, case["request_blocks"], len(case["groups"]))
    consumers = consumer_rows(
        phase, artifact.scenario.history_tokens + 1, case, metrics, control.consumers
    )
    rows = producers + consumers
    if len({(r["owner"], r["boundary"], r["field"], r["direction"]) for r in rows}) != len(rows):
        raise ValueError("duplicate metadata charge")
    credit = sum(r["credited_bytes"] for r in consumers)
    if credit != 744:
        raise ValueError("incorrect v5 index attribution")
    reads = sum(r["size_bytes"] for r in rows if r["direction"] == "read")
    writes = sum(r["size_bytes"] for r in rows if r["direction"] == "write")
    return dict(
        scope="F06-C",
        formula=SCOPE,
        selected=False,
        model_commit=pool["model_commit"],
        runtime_commit=pool["runtime_commit"],
        profile_sha256=pool["profile_sha256"],
        snapshot_files=pool["snapshot_files"],
        pool_sources=pool["sources"],
        addressing_sources=receipt,
        history_tokens=pool["history_tokens"],
        target_tokens_per_second=pool["target_tokens_per_second"],
        assumptions=[
            *pool["assumptions"],
            "仅限真实单行纯 Decode，非 FULL graph，无额外块、共享命中、迁移或外部搬运。",
            "S=0 仅条件边界，不证明实际首段会走 Decode。",
        ],
        manager_block_tokens=case["manager_block_tokens"],
        conditional_kernel_block_tokens=case["manager_block_tokens"],
        state_copy=dict(
            align_precopy_bytes=0,
            align_postcopy_bytes=0,
            partial_hit_cow_bytes=0,
            decode_prefill_gather_scatter_bytes=0,
            all_copy_bytes=None,
            reason="非 align，无投机、前缀命中和 prefill。v5 已计状态更新，其余搬运未知。",
        ),
        accesses=rows,
        summary=dict(
            active_metadata_read_bytes=reads,
            active_metadata_write_bytes=writes,
            v5_index_read_bytes=credit,
            uncredited_read_bytes=reads - credit,
            uncredited_write_bytes=writes,
            total_metadata_read_bytes=None,
            total_metadata_write_bytes=None,
            reason="仅核算有效行选定动态字段。表更新、静态描述符、填充、暂存与其他访问未计。",
        ),
    )
