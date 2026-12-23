"""F05-A: independent checkpoint inventory and conditional Marlin storage payloads."""

from collections import Counter
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.conv_conditions import verify_case_sources
from model2hardware.expert_parameters import (
    EXPERTS,
    HIDDEN,
    INTER,
    banks,
    check_selection_ir,
    inventory,
    verify_config,
)
from model2hardware.expert_parameters import (
    TOPK as TOPK,
)
from model2hardware.expert_parameters import (
    marlin_layout as marlin_layout,
)
from model2hardware.kimi3 import _check_scenario
from model2hardware.linear_path_sources import (
    expert_layout_sources,
    expert_padding_sources,
    marlin_native_sources,
)
from model2hardware.runtime_profile import SEMANTICS_PROFILE, load_runtime_baseline
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    MANIFEST_SHA256,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT
from model2hardware.weight_binding import weight_bindings


def check_selection(artifact: Artifact, phase: str) -> None:
    check_selection_ir(artifact.ir, phase)


def audit(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    profile = load_runtime_baseline(SEMANTICS_PROFILE)
    case = _check_scenario(artifact.scenario, root, runtime_profile=profile)
    verify_case_sources(root, DEFAULT_MANIFEST)
    sources = load_kimi3_sources(root)
    sources.snapshot.code_sources[0].files.extend(load_kimi3_runtime_baseline_evidence(root))
    checkpoint = sources.checkpoint
    if (
        checkpoint is None
        or artifact.snapshot != sources.snapshot
        or artifact.analysis is None
        or artifact.analysis.formula_version != "m2-resource-8-decode-output"
    ):
        raise ValueError("expected fixed K3 v4 I04 artifact")
    verify_config(sources.text_config)
    if HIDDEN % 256 or INTER % 128:
        raise ValueError("expected unpadded Marlin dimensions")
    phase = case.id + ".decode"
    check_selection(artifact, phase)
    bindings = weight_bindings(sources.text_config, phase)
    actual = {t.id: t for t in artifact.ir.tensors if t.role == "weight"}
    for b in bindings:
        if b.tensor is None:
            continue
        t = actual.pop(b.tensor, None)
        if t is None or tuple(t.shape.value or []) != b.logical_shape:
            raise ValueError("weight tensor mismatch: " + b.tensor)
    if actual:
        raise ValueError("unbound IR weights")
    parts = inventory(bindings, checkpoint)
    rows = banks(phase, parts)
    text = sum(r["checkpoint_bytes"] for r in parts)
    by_role: Counter[str] = Counter()
    for part in parts:
        tid = part["tensor"]
        role = "no_decode_consumer" if tid is None else tid.removeprefix(phase + ".")
        if role.startswith("layer."):
            role = role.split(".", 2)[2]
        if part["count"] == EXPERTS:
            role += "." + part["source"].rsplit(".", 1)[1]
        by_role[role] += part["checkpoint_bytes"]
    return dict(
        scope="f05_a_conditional_marlin_payload_only",
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        manifest_sha256=MANIFEST_SHA256,
        profile_sha256=profile.sha256,
        evidence=[
            expert_layout_sources(root),
            expert_padding_sources(root),
            marlin_native_sources(root),
        ],
        scenario=case.id,
        history_tokens=case.history_tokens,
        target_tokens_per_second=case.target_tokens_per_second,
        input_formula=artifact.analysis.formula_version,
        padding=dict(
            hidden_multiple=256, intermediate_multiple=128, hidden_added=0, intermediate_added=0
        ),
        checkpoint_sha256={name: file.sha256 for name, file in checkpoint.files.items()},
        assumptions=[
            "v4 CUDA Marlin W4A16, TP=EP=1, ordinary unprocessed MXFP4 weights",
            "successful load, no DeepEP/NIXL, two gated shards, no bias or replicas",
            "16 distinct valid experts per layer; payload counts each selected matrix once",
        ],
        summary=dict(
            text_checkpoint_bytes=text,
            checkpoint_bytes_by_role=dict(by_role),
            expert_packed_bytes=sum(r["bank_bytes"] for r in rows if r["part"] == "weight"),
            expert_scale_bytes=sum(r["bank_bytes"] for r in rows if r["part"] == "weight_scale"),
            text_entries=sum(r["count"] for r in parts),
            out_of_scope_bytes=checkpoint.total_bytes - text,
            expert_entries=sum(r["count"] for r in parts if r["count"] == EXPERTS),
            expert_bank_bytes=sum(r["bank_bytes"] for r in rows),
            selected_payload_bytes=sum(r["selected_payload_bytes"] for r in rows),
            runtime_total_bytes=None,
            logical_weight_read_bytes=None,
            loading_peak_bytes=None,
        ),
        inventory=parts,
        banks=rows,
    )
