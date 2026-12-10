"""C12 interface-level evidence; no automatic expert backend or dtype selection."""

from pathlib import Path
from typing import Any

from model2hardware.attnres_sources import run as verify_norm_sources
from model2hardware.contracts import Artifact
from model2hardware.expert_sources import run
from model2hardware.loading_analysis import audit_loading
from model2hardware.mlp_analysis import header
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified, load_kimi3_sources

MOE = "vllm/model_executor/layers/fused_moe/"
PROOFS = (
    (
        "norm_dispatch",
        "vllm/model_executor/layers/layernorm.py",
        45,
        120,
        "Default-dtype parameter construction; norm output delegated to ir.ops implementation",
    ),
    (
        "selection",
        MOE + "oracle/mxfp4.py",
        756,
        825,
        "Explicit/auto backend selection depends on deployment; may reject all backends",
    ),
    (
        "factory",
        MOE + "oracle/mxfp4.py",
        2266,
        2282,
        "MXFP4 factory validates selected expert class before delegating kernel construction",
    ),
    (
        "allocate",
        MOE + "modular_kernel.py",
        1594,
        1602,
        "Modular final destination new_empty inherits original hidden_states dtype",
    ),
    (
        "finalize",
        MOE + "modular_kernel.py",
        1476,
        1549,
        "Synchronous/asynchronous finalization writes destination and returns it",
    ),
    (
        "deferred",
        MOE + "modular_kernel.py",
        1643,
        1662,
        "Deferred output bypasses the ordinary final destination",
    ),
    (
        "monolithic",
        MOE + "modular_kernel.py",
        1675,
        1765,
        "Monolithic experts return backend output through prepare_finalize; no universal cast",
    ),
    (
        "output_contract",
        MOE + "moe_output.py",
        10,
        38,
        "Unfinalized output contains route rows, weights and indices, not final token output",
    ),
)


def interface_case(kind: str, input_dtype: str | None) -> dict[str, Any]:
    """Storage contract given a premise, not proof that this backend is selected."""
    if kind not in {"modular_finalized", "monolithic", "deferred"}:
        raise ValueError("C12 unknown interface case")
    if input_dtype not in {None, "BF16", "F16", "F32"}:
        raise ValueError("C12 unsupported input storage type")
    known = kind == "modular_finalized" and input_dtype is not None
    return {
        "interface": kind,
        "input_dtype_premise": input_dtype,
        "final_token_output_dtype_under_premise": input_dtype if known else None,
        "status": "conditional_verified" if known else "unresolved",
        "selected": False,
        "internal_compute_dtype": None,
        "reason": "Original-input-typed destination returned after finalize"
        if known
        else "Unknown input or backend/deferred output requires separate producer evidence",
    }


def audit_experts(artifact: Artifact, *, sources_root: Path = Path("sources")) -> dict[str, Any]:
    base = audit_loading(artifact, sources_root=sources_root)
    receipt = run(sources_root)
    sources = load_kimi3_sources(sources_root)
    if sources.checkpoint is None:
        raise ValueError("C12 requires verified checkpoint headers")
    config = sources.text_config
    if config.get("latent_moe_use_norm") is not True:
        raise ValueError("C12 requires fixed latent norm configuration")
    records = {
        r["path"]: r for r in [*receipt["files"], *verify_norm_sources(sources_root)["files"]]
    }
    evidence = dict(base["evidence"])
    for key, name, first, last, conclusion in PROOFS:
        r = records[name]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / name, r["sha256"], r["bytes"]
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("C12 evidence range invalid")
        evidence["c12_" + key] = {
            "path": name,
            "sha256": r["sha256"],
            "url": r["url"],
            "lines": [first, last],
            "conclusion": conclusion,
        }
    rows = []
    for layer in base["layers"]:
        if layer["kind"] != "MoE":
            continue
        i = layer["layer_index"]
        weight = header(
            sources.checkpoint,
            f"language_model.model.layers.{i}.block_sparse_moe.routed_expert_norm.weight",
            (config["routed_expert_hidden_size"],),
        )
        rows.append(
            {
                "node_id": layer["node_id"],
                "layer_index": i,
                "latent_projection_loading": layer["projections"],
                "latent_norm_checkpoint": weight,
                "expert_interface_cases": [
                    interface_case(k, "BF16")
                    for k in ("modular_finalized", "monolithic", "deferred")
                ],
                "expert_input_dtype": None,
                "expert_output_dtype": None,
                "latent_norm_output_dtype": None,
                "latent_up_output_dtype": None,
                "final_moe_output_dtype": None,
                "status": "unresolved",
                "tail_requirements": [
                    "BF16 expert-input premise requires actual down-projection execution contract",
                    "RMSNorm dispatches through ir.ops.rms_norm; verify selected implementation",
                    "Norm checkpoint dtype does not establish activation/accumulation dtype",
                    "Ordinary runner passes no residual to latent transform; no addmm_ shortcut",
                    "Final shared+routed add needs both producer dtypes, not shared BF16 alone",
                ],
            }
        )
    return {
        "purpose": "developer_expert_interface_audit",
        "report_version": "m2c12-expert-1",
        "profile": base["profile"],
        "profile_sha256": base["profile_sha256"],
        "input_snapshot": base["input_snapshot"],
        "c12_sources": receipt,
        "evidence": evidence,
        "conditions": [
            *base["conditions"],
            "BF16 interface examples are explicit premises, not newly selected runtime conditions",
            "Modular finalized contract excludes deferred-finalize and monolithic paths",
            "Output allocation contract is not numerical correctness or backend availability proof",
        ],
        "layers": rows,
        "summary": {
            "moe_layers": len(rows),
            "norm_headers_present": sum(
                r["latent_norm_checkpoint"]["dtype"] is not None for r in rows
            ),
            "unresolved_moe_outputs": len(rows),
            "attnres_conditional_dtype_calls": base["summary"]["attnres_conditional_dtype_calls"],
        },
        "backend_selected": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
        "remaining": [
            "Concrete expert backend and prepare/finalize applicability",
            "Latent RMSNorm IR dispatch and up GEMM output boundary",
            "Final combined MoE/AttnRes dtype proof; no product backfill",
        ],
    }
