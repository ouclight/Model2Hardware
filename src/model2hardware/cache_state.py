"""F06-A: reconcile active state independently of the unselected hybrid pool."""

from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.hybrid_layout import active_states
from model2hardware.hybrid_layout import state_row as state_row
from model2hardware.linear_path_sources import mla_memory_sources
from model2hardware.mla_memory import page_case
from model2hardware.runtime_profile import WEIGHTS_PROFILE, WEIGHTS_PROFILE_SHA256
from model2hardware.scenarios import make_kimi3_decode_scenario
from model2hardware.snapshots import (
    RUNTIME_KDA,
    RUNTIME_STATES,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

Row = dict[str, Any]


def tail_cases(tokens: int) -> list[Row]:
    result = []
    for page in (16, 32, 64, 96, 128):
        case = page_case(tokens, page, 576 * 2, 96)
        count = case["pages_per_layer"]
        result.append(
            dict(
                selected=False,
                tokens_per_page=page,
                pages_per_layer=count,
                tail_tokens_per_layer=count * page - tokens,
                mla_tail_bytes=24 * case["unused_tail_B"],
                mla_whole_pages_bytes=24 * count * case["page_payload_B"],
            )
        )
    return result


def audit(artifact: Artifact, root: Path = Path("sources")) -> Row:
    scenario = artifact.scenario
    fixed = load_kimi3_sources(root)
    fixed.snapshot.code_sources[0].files.extend(load_kimi3_runtime_baseline_evidence(root))
    if (
        artifact.snapshot != fixed.snapshot
        or artifact.analysis is None
        or artifact.analysis.formula_version != "m2-resource-11-weight-reads"
        or artifact.analysis.completeness != "partial"
        or artifact.runtime_bindings
        or scenario
        != make_kimi3_decode_scenario(
            sources_root=root,
            target_tokens_per_second=scenario.target_tokens_per_second,
            history_tokens=scenario.history_tokens,
            runtime_profile_path=WEIGHTS_PROFILE,
        )
    ):
        raise ValueError("expected fixed F05-I04 v5 artifact")
    receipt = mla_memory_sources(root)
    rows = active_states(
        artifact.ir, fixed.text_config, scenario.id + ".decode", scenario.history_tokens
    )
    totals = {
        name: sum(r["active_bytes"] for r in rows if r["state"] == name)
        for name in ("conv_history", "recurrent", "latent_kv")
    }
    # The v5 resident subtotal already includes these states once.
    weights = [s.capacity for s in artifact.ir.storages if s.category == "weight"]
    if any(m.status != "known" for m in weights):
        raise ValueError("unexpected v5 weight capacity")
    resident = sum(m.value or 0 for m in weights) + sum(totals.values())
    (root_metric,) = (
        r.metric
        for r in artifact.analysis.metrics
        if r.node_id == scenario.id and r.name == "resident_capacity"
    )
    if (
        root_metric.status != "incomplete"
        or root_metric.value is not None
        or root_metric.known_subtotal != resident
    ):
        raise ValueError("v5 root capacity differs from unique weight and active state")
    return dict(
        scope="F06-A",
        snapshot_files=[
            f.model_dump()
            for f in [*fixed.snapshot.files, *fixed.snapshot.code_sources[0].files]
            if f.path in {"config.json", RUNTIME_KDA, RUNTIME_STATES}
        ],
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        profile_sha256=WEIGHTS_PROFILE_SHA256,
        cache_sources=receipt,
        history_tokens=scenario.history_tokens,
        target_tokens_per_second=scenario.target_tokens_per_second,
        states=rows,
        mla_page_cases=tail_cases(scenario.history_tokens + 1),
        summary=dict(
            active_by_state=totals,
            resident_subtotal_bytes=resident,
            active_bytes=sum(totals.values()),
            allocated_pool_bytes=None,
            null_block_bytes=None,
            state_copy_bytes=None,
            metadata_access_bytes=None,
            reason="未选择页长和池规模，混合分组、保留块、复制和寻址仍待核验。",
        ),
    )
