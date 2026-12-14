"""C14 source-backed dispatch policies, not a deployment or backend selector."""

from pathlib import Path
from typing import Any

from model2hardware.activation_sources import run as activation_sources
from model2hardware.dispatch_sources import run
from model2hardware.expert_sources import run as expert_sources
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified
from model2hardware.tail_sources import run as tail_sources

PROOFS = (
    ("cuda_default", "vllm/platforms/cuda.py", 752, 775),
    ("merge", "vllm/config/kernel.py", 489, 516),
    ("install", "vllm/config/kernel.py", 75, 95),
    ("worker", "vllm/v1/worker/worker_base.py", 99, 104),
    ("import", "vllm/platforms/interface.py", 269, 275),
    ("register", "vllm/kernels/__init__.py", 1, 7),
    ("c_norm", "vllm/kernels/vllm_c.py", 9, 44),
    ("oink_norm", "vllm/kernels/oink_ops.py", 18, 88),
    ("native_norm", "vllm/ir/ops/layernorm.py", 9, 21),
    ("filter", "vllm/ir/op.py", 377, 419),
    ("expert_gates", "vllm/model_executor/layers/fused_moe/modular_kernel.py", 640, 696),
    ("oracle", "vllm/model_executor/layers/fused_moe/oracle/base.py", 179, 238),
    ("expert_order", "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py", 461, 485),
    ("expert_selection", "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py", 756, 819),
    ("expert_factory", "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py", 2242, 2263),
)


def norm_priority(
    *, inductor: bool, compile_enabled: bool, oink: bool, user: tuple[str, ...] = ()
) -> list[str]:
    """CUDA configuration order before registration/support filtering."""
    if any(type(v) is not bool for v in (inductor, compile_enabled, oink)):
        raise ValueError("C14 requires explicit boolean premises")
    if not isinstance(user, tuple) or any(not isinstance(p, str) or not p for p in user):
        raise ValueError("C14 invalid user priority")
    defaults = ["native"] if inductor and compile_enabled else ["vllm_c", "native"]
    if oink:
        defaults = ["oink", *defaults]
    return [*user, *(p for p in defaults if p not in user)]


def norm_contract(provider: str, dtype: str | None) -> dict[str, Any]:
    if provider not in {"native", "vllm_c", "oink"}:
        raise ValueError("C14 unreviewed norm provider")
    if dtype not in {None, "BF16", "F16", "F32"}:
        raise ValueError("C14 unreviewed input storage dtype")
    output = dtype if provider in {"native", "vllm_c"} else None
    return {
        "provider": provider,
        "input_dtype_premise": dtype,
        "output_dtype_under_successful_call": output,
        "selected": False,
        "execution_verified": False,
        "status": "conditional_verified" if output else "unresolved",
        "reason": "Explicit original-dtype return or input-typed destination"
        if provider != "oink"
        else "External op result; view_as changes shape, not dtype",
    }


def audit_dispatch(sources_root: Path = Path("sources")) -> dict[str, Any]:
    receipts = [f(sources_root) for f in (run, activation_sources, expert_sources, tail_sources)]
    records = {r["path"]: r for receipt in receipts for r in receipt["files"]}
    evidence = {}
    for key, path, first, last in PROOFS:
        record = records[path]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / path,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("C14 invalid evidence range")
        evidence[key] = {**record, "lines": [first, last]}
    return {
        "purpose": "developer_dispatch_policy_audit",
        "report_version": "m2c14-dispatch-1",
        "runtime_commit": RUNTIME_COMMIT,
        "sources": receipts[0],
        "evidence": evidence,
        "scope": "CUDA policy and source contracts only; not an Artifact or deployment probe",
        "norm_cases": [
            {
                "inductor": i,
                "compile_enabled": c,
                "oink": o,
                "priority_before_support_filter": norm_priority(
                    inductor=i, compile_enabled=c, oink=o
                ),
                "selected": False,
            }
            for i in (False, True)
            for c in (False, True)
            for o in (False, True)
        ],
        "norm_contracts": [norm_contract(p, "BF16") for p in ("native", "vllm_c", "oink")],
        "expert_gates": [
            "current_device",
            "act_and_mul",
            "activation",
            "quantization_scheme",
            "parallel_config",
            "hash_routing_for_monolithic",
            "require_decomposed_backend",
            "routing_method",
            "router_logits_dtype",
            "hidden_dim",
            "activation_format",
            "batch_invariance",
            "lora",
        ],
        "conclusions": [
            "WorkerBase installs priority; platform import registers built-in IR implementations",
            "User priorities precede appended platform defaults; support filtering still required",
            "Native and vllm_c preserve input storage dtype under successful-call conditions",
            "OINK availability needs capability and external registration; output dtype unproven",
            "Oracle tests concrete classes; auto picks first supported, explicit request may raise",
            "Factory revalidates expert configuration even when oracle is bypassed",
            "C13 batch-invariant example also requires experts supporting batch invariance",
        ],
        "remaining": [
            "Concrete expert class device/shape/routing admissibility and output contract",
            "Compiled lowering, external plugins and other linear implementations",
            "No chosen deployment: baseline MoE outputs remain unknown; no product backfill",
        ],
        "backend_selected": None,
        "runtime_execution_verified": False,
        "product_metrics_modified": False,
    }
