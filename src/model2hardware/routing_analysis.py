"""C16 fixed KIMI constructor bindings, not a runtime backend selection."""

from pathlib import Path
from typing import Any

from model2hardware.mlp_sources import run as mlp_sources
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_COMMIT,
    RUNTIME_MODEL,
    _manifest_records,
    _read_verified,
    load_kimi3_sources,
)
from model2hardware.source_ids import MODEL_COMMIT
from model2hardware.trtllm_analysis import CLASSES, audit_trtllm, class_case

FIELDS = (
    "num_experts",
    "num_experts_per_token",
    "num_expert_group",
    "topk_group",
    "use_grouped_topk",
    "moe_router_activation_func",
    "moe_renormalize",
    "routed_scaling_factor",
    "hidden_act",
    "routed_expert_hidden_size",
    "moe_intermediate_size",
    "latent_moe_use_norm",
)


def bind_config(config: dict[str, Any]) -> dict[str, Any]:
    """Bind explicit fields only; do not substitute runtime defaults for omissions."""
    required = (*FIELDS, "num_hidden_layers", "first_k_dense_replace", "moe_layer_freq")
    if any(key not in config for key in required):
        raise ValueError("C16 requires explicit configuration fields")
    n, first, freq = (
        config[k] for k in ("num_hidden_layers", "first_k_dense_replace", "moe_layer_freq")
    )
    if any(type(v) is not int for v in (n, first, freq)) or not (0 <= first <= n and freq > 0):
        raise ValueError("C16 invalid layer rule")
    return {
        "parameters": {key: config[key] for key in FIELDS},
        "layer_indices": [i for i in range(n) if i >= first and i % freq == 0],
        "scope": "stock KimiMoE non-MegaMoE constructor, no configuration overrides",
        "has_hash_routing": False,
        "correction_bias_present": True,
        "gate_output_dtype": "F32",
        "factory_router_logits_dtype_argument": None,
        "routing_method": None,
        "require_decomposed_backend": None,
        "reason": "Factory derives decomposed requirement from substitution/router support, "
        "not from the presence of a latent output transform",
    }


def audit_routing(sources_root: Path = Path("sources")) -> dict[str, Any]:
    source = load_kimi3_sources(sources_root)
    receipt = mlp_sources(sources_root)
    prior = audit_trtllm(sources_root)
    _, original = _manifest_records(DEFAULT_MANIFEST)
    runtime_records = {r["path"]: r for r in receipt["files"]}
    runtime_records[RUNTIME_MODEL] = original["runtime/" + RUNTIME_MODEL]
    base = "vllm/model_executor/layers/fused_moe/"
    proofs = (
        ("constructor", RUNTIME_MODEL, 365, 590),
        ("layer_rule", RUNTIME_MODEL, 708, 720),
        ("factory_defaults", base + "layer.py", 95, 145),
        ("factory_config", base + "layer.py", 310, 399),
        ("router_dispatch", base + "router/router_factory.py", 125, 275),
    )
    evidence = {}
    for key, path, start, end in proofs:
        record = runtime_records[path]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / path,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= start <= end <= len(raw.splitlines()):
            raise ValueError("C16 invalid evidence range")
        evidence[key] = {**record, "lines": [start, end]}
    binding = bind_config(source.text_config)
    return {
        "purpose": "developer_kimi_routing_binding_audit",
        "report_version": "m2c16-routing-1",
        "model_commit": MODEL_COMMIT,
        "runtime_commit": RUNTIME_COMMIT,
        "config_evidence": original["model/config.json"],
        "evidence": evidence,
        "candidate_evidence": prior["evidence"],
        "binding": binding,
        "candidate_cases": [class_case(name, has_hash_routing=False) for name in CLASSES],
        "batch_invariant_cases": [
            class_case(name, has_hash_routing=False, batch_invariant=True) for name in CLASSES
        ],
        "routing_dispatch": {
            "premise": "non-CPU stock factory, no routing simulation or injected router",
            "degenerate_grouping": True,
            "scaling_handled_downstream": True,
            "routing_method_preserved": None,
            "router_class": None,
            "remaining_candidates": ["GroupedTopKRouter", "FusedTopKBiasRouter"],
            "reason": "One group alone does not prove fallback; advertised method equality "
            "must also hold. get_routing_method_type and concrete router support remain unverified",
        },
        "remaining": [
            "Verify routing method enum and concrete router monolithic support",
            "Review DeepGEMM/Marlin/Humming candidate implementations and prepare/finalize",
            "Validate actual device, activation quant key, parallelism and linear providers",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
