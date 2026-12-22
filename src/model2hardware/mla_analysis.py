"""F03-A. Conditional MLA payloads and selector gates, never product charges."""

from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact, Metric
from model2hardware.conv_conditions import CASES_SHA256, verify_case_sources
from model2hardware.dispatch_sources import run as dispatch_sources
from model2hardware.kimi3 import _check_scenario, _layer_kinds
from model2hardware.linear_path_sources import mla_sources
from model2hardware.mla_conditions import verify_mla_layers
from model2hardware.runtime_profile import CONV_PROFILE, load_runtime_baseline
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    MANIFEST_SHA256,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)


def payloads(
    history: int, heads: int, rank: int, shared: int, nope: int, value: int
) -> dict[str, int]:
    """One valid new cache slot. Query and operand payloads assume BF16 storage."""
    if (
        type(history) is not int
        or history < 0
        or any(type(x) is not int or x < 1 for x in (heads, rank, shared, nope, value))
    ):
        raise ValueError("invalid MLA geometry")
    entry = 2 * (rank + shared)
    return {
        "cache_before_B": history * entry,
        "cache_insert_B": entry,
        "cache_active_after_B": (history + 1) * entry,
        "packed_query_B": heads * entry,
        "uk_operand_B": 2 * heads * nope * rank,
        "uv_operand_B": 2 * heads * rank * value,
        "q_absorb_MAC": heads * nope * rank,
        "v_expand_MAC": heads * rank * value,
        "qk_MAC": heads * (history + 1) * (rank + shared),
        "pv_MAC": heads * (history + 1) * rank,
    }


def selector_case(heads: int, block: int | None) -> dict[str, Any]:
    """Only the dense SM100/BF16 case. Framework blocks can span multiple kernel blocks."""
    if (
        type(heads) is not int
        or heads < 1
        or (block is not None and (type(block) is not int or block < 1))
    ):
        raise ValueError("invalid head count or block size")
    tile = 8 if heads <= 8 else 16 if heads <= 32 else 64
    fits = heads % min(heads, tile) == 0
    return {
        "framework_block_tokens": block,
        "flashinfer_block_gate": block is None or block % 32 == 0,
        "triton_block_gate": block is None or block % 16 == 0,
        "flashinfer_trtllm_head_tile_fits": fits,
        "flashinfer_requested_backend_if_called": (
            None if fits or (block is not None and block % 32 != 0) else "cute-dsl"
        ),
        "selected_backend": None,
        "kernel_page_tokens": None,
    }


def triton_scratch(max_seq_len: int, sm_count: int, heads: int, rank: int) -> dict[str, int]:
    """Non-batch-invariant single row with no sliding window. Not the pool reservation."""
    if any(type(x) is not int or x < 1 for x in (max_seq_len, sm_count, heads, rank)):
        raise ValueError("invalid Triton workspace inputs")
    work = max(1, max_seq_len // 512)
    splits = min(1 << (work - 1).bit_length(), 2 * sm_count)
    return {"splits": splits, "logits_B": 4 * heads * splits * (rank + 1)}


def audit_mla(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    profile = load_runtime_baseline(CONV_PROFILE)
    scenario = _check_scenario(artifact.scenario, root, runtime_profile=profile)
    verify_case_sources(root, DEFAULT_MANIFEST)
    receipt = mla_sources(root)
    cuda = next(r for r in dispatch_sources(root)["files"] if r["path"] == "vllm/platforms/cuda.py")
    source = load_kimi3_sources(root)
    source.snapshot.code_sources[0].files.extend(load_kimi3_runtime_baseline_evidence(root))
    if (
        artifact.snapshot != source.snapshot
        or source.checkpoint is None
        or artifact.analysis is None
        or artifact.analysis.formula_version != "m2-resource-3-kda-conv"
    ):
        raise ValueError("F03 requires the fixed v2 snapshot and analysis")
    config = source.text_config
    heads, rank, shared, nope, value = (
        config[k]
        for k in (
            "num_attention_heads",
            "kv_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "v_head_dim",
        )
    )
    layers = verify_mla_layers(
        artifact.ir, scenario, config, _layer_kinds(config), source.checkpoint
    )
    history = scenario.history_tokens
    amounts = payloads(history, heads, rank, shared, nope, value)
    metrics: dict[tuple[str, str], Metric] = {}
    for row in artifact.analysis.metrics:
        if row.name in ("macs", "flops", "logical_read", "logical_write"):
            key = (row.node_id, row.name)
            if key in metrics:
                raise ValueError("ambiguous MLA audit metric")
            metrics[key] = row.metric
    for layer in layers:
        a = layer["node_id"]
        layer.update(amounts)
        for op in ("q_absorb", "v_expand", "qk", "pv"):
            for name_metric, factor in (("macs", 1), ("flops", 2)):
                metric = metrics.get((a + "." + op, name_metric))
                if metric is None or metric.value != factor * amounts[op + "_MAC"]:
                    raise ValueError("MLA contraction mismatch: " + a + "." + op)
        for op in ("w_uk", "w_uv"):
            if any(
                (a + "." + op, key) not in metrics or metrics[a + "." + op, key].value != 0
                for key in ("logical_read", "logical_write")
            ):
                raise ValueError("load-time view charged at Decode")
    return {
        "purpose": "f03a_dense_mla_static_audit_v1",
        "applied_to_product": False,
        "scenario": scenario.model_dump(mode="json"),
        "snapshot": source.snapshot.model_dump(mode="json"),
        "manifest_sha256": MANIFEST_SHA256,
        "conditions_sha256": CASES_SHA256,
        "cuda": cuda,
        "selector_sources": receipt,
        "evidence_spec": "docs/M2_F03_MLA_SPEC.md",
        "assumptions": [
            "F02 v2, ordinary causal Decode, no backend overrides, one valid slot",
            "SM100 family, BF16 default dtype, BF16 ql_nope and absorbed operands conditional",
            "No sliding window, ALiBi, logit cap, KV connector or special cache layout",
            "No cache copies, page padding or repeated loads included in active payloads",
        ],
        "selector": {
            "head_size": rank + shared,
            "num_heads": heads,
            "num_kv_heads": 1,
            "use_sparse": False,
            "use_mla": True,
            "ordered_dense_candidates_sm100": [
                "FLASHINFER_MLA",
                "TOKENSPEED_MLA",
                "CUTLASS_MLA",
                "FLASH_ATTN_MLA",
                "FLASHMLA",
                "TRITON_MLA",
            ],
            "reviewed_subset": ["FLASHINFER_MLA", "TRITON_MLA"],
            "effective_block_tokens": None,
            "dtype_case": "bfloat16",
            "cache_dtype": "bfloat16",
            "qk_nope_head_dim": nope,
            "qk_scale_dimension": nope + shared,
            "block_cases": [selector_case(heads, b) for b in (None, 16, 32, 64)],
            "flashinfer_shared_workspace_request_B_if_called": 128 * 1024 * 1024,
            "triton_logits_B_per_split_if_called": triton_scratch(1, 1, heads, rank)["logits_B"],
            "actual_scratch_B": None,
            "deployment_verified": False,
        },
        "layers": layers,
        "summary": {
            "layers": len(layers),
            "history": history,
            "cache_pool_B": None,
            "cache_read_B": None,
            "physical_kv_b_copies": None,
            "selected_backend": None,
            **{k: v * len(layers) for k, v in amounts.items() if k.startswith("cache_")},
        },
    }
