"""C11 static configuration/latent weight loading proof; no runtime selection."""

import copy
import json
from pathlib import Path
from typing import Any

from model2hardware.activation_analysis import KDA, LAYERS
from model2hardware.attnres_sources import run as verify_attnres_sources
from model2hardware.contracts import Artifact
from model2hardware.kda_producer_sources import verify as verify_producer_sources
from model2hardware.loading_sources import RECEIPT, run
from model2hardware.mlp_analysis import audit_mlp
from model2hardware.runtime_profile import DEFAULT_PROFILE
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_COMMIT,
    _manifest_records,
    _read_verified,
)
from model2hardware.source_ids import MODEL_COMMIT, MODEL_REPOSITORY

PROOFS = (
    (
        "order",
        "vllm/config/model.py",
        939,
        942,
        "Model-specific update precedes quant verification",
    ),
    ("hook", "vllm/config/model.py", 1525, 1540, "Architecture selects model config updater"),
    (
        "registry",
        "vllm/model_executor/models/config.py",
        1572,
        1573,
        "K3 and MTP hook registration",
    ),
    (
        "normalize",
        "vllm/model_executor/models/config.py",
        786,
        816,
        "Matching root/text/architecture dictionaries each change method to mxfp4",
    ),
    (
        "resolve",
        "vllm/config/model.py",
        1403,
        1481,
        "Architecture config drives resolution; conflicting explicit method raises",
    ),
    (
        "config_class",
        LAYERS + "quantization/__init__.py",
        171,
        178,
        "mxfp4 resolves to Mxfp4Config, distinct from compressed-tensors and GPT-OSS",
    ),
    (
        "linear_method",
        LAYERS + "quantization/mxfp4.py",
        56,
        114,
        "Mxfp4Config ignores checkpoint groups for LinearBase: unquantized fallback",
    ),
    (
        "gpt_oss",
        LAYERS + "quantization/mxfp4.py",
        125,
        149,
        "GPT-OSS override requires model_type gpt_oss, not Kimi",
    ),
    (
        "mapping",
        "vllm/model_executor/models/interfaces.py",
        1259,
        1298,
        "SupportsQuant applies name mapper and packed module mapping, not dtype conversion",
    ),
    (
        "loader_dispatch",
        "vllm/model_executor/models/utils.py",
        388,
        487,
        "AutoWeightsLoader delegates child load_weights; maps checkpoint names",
    ),
    (
        "construct",
        LAYERS + "linear.py",
        181,
        209,
        "Unquantized method creates ordinary weight in params_dtype",
    ),
    (
        "dtype",
        LAYERS + "linear.py",
        280,
        299,
        "Absent explicit params_dtype uses loader default dtype",
    ),
    (
        "copy",
        LAYERS + "linear.py",
        406,
        416,
        "ReplicatedLinear checks exact shape and copies into constructed parameter",
    ),
    (
        "config_factory",
        "vllm/model_executor/model_loader/weight_utils.py",
        210,
        298,
        "Resolved method chooses config class; online composition absent under conditions",
    ),
    (
        "hf_config",
        "vllm/transformers_utils/configs/kimi_k3.py",
        125,
        134,
        "Text quantization config propagates to root HF config",
    ),
    (
        "latent",
        KDA + "model.py",
        480,
        507,
        "Latent projections are ReplicatedLinear and receive model quant_config",
    ),
    (
        "names",
        KDA + "model.py",
        1331,
        1500,
        "Latent ordinary weight bypasses packed expert renaming and stacked projections",
    ),
)


def normalize_case(
    quant: dict[str, Any],
    architecture: str,
    *,
    user_quant: str | None = None,
    extra_overrides: bool = False,
) -> dict[str, Any]:
    """Reviewed hook and fixed no-extra-overrides case, not generic vLLM emulation."""
    normalized = copy.deepcopy(quant)
    changed = (
        architecture in {"KimiK3ForConditionalGeneration", "KimiK3MTPModel"}
        and quant.get("quant_method") == "compressed-tensors"
        and quant.get("format") == "mxfp4-pack-quantized"
    )
    if changed:
        normalized["quant_method"] = "mxfp4"
    method = normalized.get("quant_method")
    conflict = user_quant is not None and user_quant != method
    covered = changed and not conflict and not extra_overrides
    return {
        "recorded_method": quant.get("quant_method"),
        "normalized_config": normalized,
        "hook_applies": changed,
        "user_quantization": user_quant,
        "extra_overrides": extra_overrides,
        "status": "unresolved"
        if extra_overrides
        else (
            "configuration_conflict"
            if conflict
            else "conditional_verified"
            if covered
            else "outside_reviewed_case"
        ),
        "effective_method_under_conditions": "mxfp4" if covered else None,
        "linear_method_under_conditions": "UnquantizedLinearMethod" if covered else None,
        "backend_selected": None,
    }


def trace_layers(layers: list[dict[str, Any]], case: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    seen: set[str] = set()
    for layer in layers:
        projections = []
        for old in layer["routed_projections"]:
            prefix = old["runtime_prefix"]
            header = old["checkpoint"]
            if prefix in seen or header["name"] != prefix + ".weight":
                raise ValueError("C11 duplicate or mismatched projection binding")
            seen.add(prefix)
            compatible = (
                case["linear_method_under_conditions"] == "UnquantizedLinearMethod"
                and header["dtype"] == "BF16"
                and header["source"] is not None
                and not old["packed_present"]
                and not old["scale_present"]
            )
            projections.append(
                {
                    "runtime_prefix": prefix,
                    "checkpoint": copy.deepcopy(header),
                    "c10_direct_config_gap": old["configuration_header_gap"],
                    "ordinary_parameter_name": prefix + ".weight",
                    "parameter_dtype_under_conditions": "BF16" if compatible else None,
                    "load_name_shape_dtype_compatible": compatible,
                    "c10_gap_explained_by_normalization": compatible
                    and old["configuration_header_gap"],
                    "checkpoint_to_mxfp4_conversion_required": False if compatible else None,
                    "runtime_output_dtype": None,
                    "status": "conditional_verified" if compatible else "unresolved",
                }
            )
        rows.append(
            {
                "node_id": layer["node_id"],
                "layer_index": layer["layer_index"],
                "kind": layer["kind"],
                "projections": projections,
                "moe_output_dtype": None,
            }
        )
    return rows


def audit_loading(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
    receipt_path: Path = RECEIPT,
) -> dict[str, Any]:
    base = audit_mlp(
        artifact, sources_root=sources_root, manifest_path=manifest_path, profile_path=profile_path
    )
    receipt = run(sources_root, receipt_path)
    _, original = _manifest_records(manifest_path)
    record = original["model/config.json"]
    config = json.loads(
        _read_verified(
            sources_root / "models" / MODEL_REPOSITORY / MODEL_COMMIT / "config.json",
            record["sha256"],
            record["bytes"],
        )
    )
    if config.get("architectures") != ["KimiK3ForConditionalGeneration"]:
        raise ValueError("C11 unexpected architecture")
    quant = config["text_config"]["quantization_config"]
    case = normalize_case(quant, config["architectures"][0])
    if not case["hook_applies"]:
        raise ValueError("C11 fixed normalization condition absent")
    records = {
        r["path"]: r
        for r in [
            *verify_producer_sources(sources_root)["files"],
            *verify_attnres_sources(sources_root)["files"],
            *receipt["files"],
        ]
    }
    evidence = copy.deepcopy(base["evidence"])
    for key, name, first, last, conclusion in PROOFS:
        r = records.get(name) or original.get("runtime/" + name)
        if r is None:
            raise ValueError("C11 missing evidence receipt: " + name)
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / name,
            r["sha256"],
            r.get("bytes", 1024 * 1024),
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("C11 invalid evidence range")
        evidence["c11_" + key] = {
            "path": name,
            "sha256": r["sha256"],
            "url": r["url"],
            "lines": [first, last],
            "conclusion": conclusion,
        }
    rows = trace_layers(base["layers"], case)
    projections = [p for r in rows for p in r["projections"]]
    return {
        "purpose": "developer_loading_audit",
        "report_version": "m2c11-loading-1",
        "profile": base["profile"],
        "profile_sha256": base["profile_sha256"],
        "input_snapshot": base["input_snapshot"],
        "c11_sources": receipt,
        "evidence": evidence,
        "case": case,
        "explicit_compressed_tensors_case": normalize_case(
            quant, config["architectures"][0], user_quant="compressed-tensors"
        ),
        "conditions": [
            *base["conditions"],
            "Stock KimiK3 architecture hook before quant resolution; no custom method override",
            "Ordinary initial BF16 loader; no online quantization, plugin, "
            "reload or adapter override",
            "User quantization omitted or mxfp4; explicit compressed-tensors conflicts after hook",
            "C10 original-config dispatch is superseded only for this normalized case",
        ],
        "layers": rows,
        "summary": {
            "latent_projections": len(projections),
            "conditional_compatible_loads": sum(
                p["load_name_shape_dtype_compatible"] for p in projections
            ),
            "c10_gaps_explained": sum(p["c10_gap_explained_by_normalization"] for p in projections),
            "unresolved_moe_outputs": base["summary"]["unresolved_mlp_outputs"],
            "attnres_conditional_dtype_calls": base["summary"]["attnres_conditional_dtype_calls"],
        },
        "backend_selected": None,
        "runtime_execution_verified": False,
        "product_metrics_modified": False,
        "remaining": [
            "Routed expert output storage dtype and ordinary latent up-projection input contract",
            "MoE final out-of-place add and native AttnRes execution validity",
            "No GPU execution, complete loader validation, resource backfill or product selection",
        ],
    }
