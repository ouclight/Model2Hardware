"""C13 latent-tail contracts: conditional storage types, never backend selection."""

from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.expert_analysis import audit_experts, interface_case
from model2hardware.kda_producer_sources import verify as verify_linear_sources
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified
from model2hardware.tail_sources import run

PROOFS = (
    (
        "batch_bridge",
        "vllm/model_executor/determinism/batch_invariant.py",
        775,
        781,
        "CUDA mm_batch_invariant delegates to matmul_persistent without output dtype override",
    ),
    (
        "native_norm",
        "vllm/ir/ops/layernorm.py",
        9,
        21,
        "Native RMSNorm computes variance in FP32 and returns original input storage dtype",
    ),
    (
        "dispatch",
        "vllm/ir/op.py",
        322,
        361,
        "Empty priority uses native; otherwise provider support and argument checks "
        "select implementation",
    ),
    (
        "priority",
        "vllm/ir/op.py",
        377,
        419,
        "Priority filters unsupported providers and can append native fallback; "
        "startup can set defaults",
    ),
)


def tail_case(
    input_dtype: str | None,
    *,
    linear: str = "unselected",
    expert: str = "modular_finalized",
    norm: str = "unselected",
    shared_dtype: str | None = None,
) -> dict[str, Any]:
    """Compose a bounded BF16 contract case; unknown producers stay unknown.

    The batch-invariant case additionally requires matching BF16 weights,
    CUDA applicability, no autocast/online overrides and ordinary no-residual
    tail invocation. These are premises, not added runtime profile settings.
    """
    if input_dtype not in {None, "BF16"} or shared_dtype not in {None, "BF16"}:
        raise ValueError("C13 only reviews BF16 storage premises")
    if linear not in {"unselected", "batch_invariant_bf16"}:
        raise ValueError("C13 unreviewed linear implementation")
    if norm not in {"unselected", "native"}:
        raise ValueError("C13 unreviewed norm implementation")
    down = input_dtype if linear == "batch_invariant_bf16" else None
    routed = interface_case(expert, down)["final_token_output_dtype_under_premise"]
    normalized = routed if norm == "native" else None
    up = normalized if linear == "batch_invariant_bf16" else None
    merged = "BF16" if up == shared_dtype == "BF16" else None
    return {
        "input_dtype_premise": input_dtype,
        "shared_dtype_premise": shared_dtype,
        "linear_case": linear,
        "expert_case": expert,
        "norm_case": norm,
        "down_output_dtype": down,
        "expert_output_dtype": routed,
        "norm_output_dtype": normalized,
        "up_output_dtype": up,
        "merged_output_dtype": merged,
        "native_norm_variance_dtype": "F32" if norm == "native" else None,
        "gemm_accumulation_dtype": None,
        "selected": False,
        "status": "conditional_verified" if merged else "unresolved",
    }


def audit_tail(artifact: Artifact, *, sources_root: Path = Path("sources")) -> dict[str, Any]:
    base = audit_experts(artifact, sources_root=sources_root)
    receipt = run(sources_root)
    records = {
        r["path"]: r for r in [*receipt["files"], *verify_linear_sources(sources_root)["files"]]
    }
    evidence = dict(base["evidence"])
    for key, name, first, last, conclusion in PROOFS:
        record = records[name]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / name,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("C13 invalid evidence range")
        evidence["c13_" + key] = {
            "path": name,
            "sha256": record["sha256"],
            "url": record["url"],
            "lines": [first, last],
            "conclusion": conclusion,
        }
    rows = []
    for layer in base["layers"]:
        rows.append(
            {
                **layer,
                "tail_contract_cases": [
                    tail_case("BF16"),
                    *[
                        tail_case(
                            "BF16",
                            linear="batch_invariant_bf16",
                            expert=kind,
                            norm="native",
                            shared_dtype="BF16",
                        )
                        for kind in ("modular_finalized", "monolithic", "deferred")
                    ],
                ],
                "tail_requirements": [
                    "Deployment IR priority/provider and compiled lowering remain unselected",
                    "Batch-invariant BF16 example is not a newly selected linear backend",
                    "Concrete expert backend availability/prepare-finalize remains unresolved",
                    "No residual shortcut; ordinary shared+routed add, TP=1 and no zero experts",
                ],
            }
        )
    return {
        **{k: v for k, v in base.items() if k not in {"layers", "summary", "remaining"}},
        "purpose": "developer_latent_tail_audit",
        "report_version": "m2c13-tail-1",
        "c13_sources": receipt,
        "evidence": evidence,
        "conditions": [
            *base["conditions"],
            "Reviewed GEMM case: CUDA batch-invariant, matching BF16 input/weight, "
            "no output dtype override",
            "Native RMSNorm case only; no inference that deployment priority is empty",
            "Shared BF16 and ordinary no-residual TP=1 merge are explicit premises",
            "All examples unselected; no autocast, online quantization or activation override",
        ],
        "layers": rows,
        "summary": {
            **base["summary"],
            "conditional_tail_examples": sum(
                c["status"] == "conditional_verified"
                for r in rows
                for c in r["tail_contract_cases"]
            ),
        },
        "remaining": [
            "Resolve deployment norm providers/priority and concrete expert applicability",
            "Review other GEMM branches before claiming an implementation-independent dtype",
            "92 baseline MoE outputs remain unknown; no product dtype or resource backfill",
        ],
    }
