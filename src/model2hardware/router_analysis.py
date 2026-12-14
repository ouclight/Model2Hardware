"""C17 static router resolution for the pinned KIMI constructor only."""

import ast
from pathlib import Path
from typing import Any

from model2hardware.router_sources import run
from model2hardware.routing_analysis import audit_routing
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified
from model2hardware.trtllm_analysis import CLASSES, class_case

BASE = "vllm/model_executor/layers/fused_moe/"


def biased_sigmoid_method(groups: int | None, renormalize: bool) -> str:
    """Reviewed biased-sigmoid branch only, not a general upstream emulator."""
    if (groups is not None and (type(groups) is not int or groups < 0)) or type(
        renormalize
    ) is not bool:
        raise ValueError("C17 invalid grouped sigmoid premise")
    if not renormalize:
        return "Unspecified"
    return "DeepSeekV3" if (groups or 0) > 0 else "MiniMax2"


def decomposed_requirement(substitution_present: bool | None) -> bool | None:
    if substitution_present is not None and type(substitution_present) is not bool:
        raise ValueError("C17 substitution must be boolean or unknown")
    # GroupedTopKRouter inherits supports_monolithic_kernels=True.
    return substitution_present


def audit_router(sources_root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_routing(sources_root)
    receipt = run(sources_root)
    evidence = {}
    classes = {}
    for record in receipt["files"]:
        path = record["path"]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / path,
            record["sha256"],
            record["bytes"],
        )
        evidence[path] = record
        if path.endswith(".py"):
            for node in ast.parse(raw).body:
                if isinstance(node, ast.ClassDef):
                    classes[node.name] = node
    # Verify inheritance and absence of overrides without importing upstream code.
    for name, parent in (("GroupedTopKRouter", "BaseRouter"), ("BaseRouter", "FusedMoERouter")):
        node = classes[name]
        if [ast.unparse(b) for b in node.bases] != [parent] or any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name in {"supports_monolithic_kernels", "kernel_routing_method_type"}
            for n in node.body
        ):
            raise ValueError("C17 inherited router contract changed")
    params = prior["binding"]["parameters"]
    if not (
        params["use_grouped_topk"] is True
        and params["num_expert_group"] == 1
        and params["topk_group"] == 1
        and params["moe_router_activation_func"] == "sigmoid"
        and params["moe_renormalize"] is True
    ):
        raise ValueError("C17 only supports the reviewed KIMI routing configuration")
    grouped = biased_sigmoid_method(params["num_expert_group"], params["moe_renormalize"])
    fallback = biased_sigmoid_method(None, params["moe_renormalize"])
    return {
        "purpose": "developer_kimi_router_resolution_audit",
        "report_version": "m2c17-router-1",
        "model_commit": prior["model_commit"],
        "runtime_commit": RUNTIME_COMMIT,
        "sources": receipt,
        "evidence": evidence,
        "constructor_evidence": prior["evidence"],
        "config_evidence": prior["config_evidence"],
        "candidate_evidence": prior["candidate_evidence"],
        "parameters": params,
        "layer_indices": prior["binding"]["layer_indices"],
        "premises": [
            "Stock non-MegaMoE non-CPU path",
            "No injected router or routing simulation",
            "No model configuration overrides; correction bias present",
        ],
        "resolution": {
            "grouped_method": grouped,
            "fallback_method": fallback,
            "routing_method_preserved": grouped == fallback,
            "router_class": "GroupedTopKRouter",
            "kernel_routing_method": grouped,
            "supports_monolithic_kernels": True,
            "has_hash_routing": False,
            "require_decomposed_backend": None,
            "require_decomposed_if_no_substitution": decomposed_requirement(False),
            "require_decomposed_if_substitution": decomposed_requirement(True),
            "trtllm_monolithic_routing_predicate": True,
        },
        "candidate_cases_no_substitution": [
            class_case(n, has_hash_routing=False, require_decomposed=False) for n in CLASSES
        ],
        "remaining": [
            "Expert substitution construction is not yet verified",
            "DeepGEMM/Marlin/Humming and prepare/finalize chains",
            "Actual device, quantization key, shape, SITU, parallelism and backend choice",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
