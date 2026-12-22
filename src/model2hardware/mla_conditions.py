"""Pinned MLA conditions and common, read-only checks for the builder and audit."""

from pathlib import Path
from typing import Any

from model2hardware.checkpoint import Checkpoint, unique_json
from model2hardware.contracts import Scenario, WorkloadIR
from model2hardware.conv_conditions import CASES_SHA256
from model2hardware.runtime_profile import (
    CONV_PROFILE,
    MLA_PROFILE_ID,
    MLA_PROFILE_SHA256,
    MLA_SETTINGS,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

MLA_CASES = Path("evals/m2/kimi3_mla_conditions.json")
MLA_CASES_SHA256 = "6a34fc919ede68d2a7e89f9a1224e3879fce0d2dfbc4bc8df11a688c0ead5397"


def verify_mla_conditions(root: Path) -> dict[str, Any]:
    cases = unique_json(_read_verified(MLA_CASES, MLA_CASES_SHA256, 16384))
    if not isinstance(cases, dict) or any(
        cases[k] != v
        for k, v in {
            "model_commit": MODEL_COMMIT,
            "runtime_commit": RUNTIME_COMMIT,
            "profile_id": MLA_PROFILE_ID,
            "profile_sha256": MLA_PROFILE_SHA256,
            "mla_case": MLA_SETTINGS["mla_case"],
            "base_conditions_sha256": CASES_SHA256,
        }.items()
    ):
        raise ValueError("MLA case identity mismatch")
    _read_verified(CONV_PROFILE, cases["base_profile_sha256"], 16384)
    for name, digest in cases["receipts"].items():
        receipt = unique_json(_read_verified(Path(name), digest, 128 * 1024))
        if receipt["commit"] != RUNTIME_COMMIT:
            raise ValueError("MLA runtime commit mismatch")
        for record in receipt["files"]:
            path = root / "runtimes" / "vllm" / RUNTIME_COMMIT / record["path"]
            raw = _read_verified(path, record["sha256"], record["bytes"])
            if len(raw) != record["bytes"]:
                raise ValueError("MLA source size mismatch")
    return cases


def verify_mla_layers(
    ir: WorkloadIR,
    scenario: Scenario,
    config: dict[str, Any],
    kinds: list[tuple[str, str]],
    checkpoint: Checkpoint,
) -> list[dict[str, Any]]:
    """Verify the fixed dense path without using product metrics or generated reports."""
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
    indices = [i for i, (kind, _) in enumerate(kinds) if kind == "MLA"]
    if (heads, rank, shared, nope, value) != (96, 512, 64, 128, 128) or len(indices) != 24:
        raise ValueError("outside reviewed dense K3 geometry")
    history = scenario.history_tokens
    entry = rank + shared
    tensors = {t.id: t for t in ir.tensors}
    nodes = {n.id: n for n in ir.nodes}
    layers = []
    phase = scenario.id + ".decode"
    expected = {phase + f".layer.{i:03d}.attention" for i in indices}
    if {k.removesuffix(".q_absorb") for k in nodes if k.endswith(".q_absorb")} != expected:
        raise ValueError("MLA layer coverage mismatch")
    metadata = tensors.get(phase + ".metadata.addressing.out")
    if metadata is None or sorted(
        c for c in metadata.consumers if c.endswith(".cache_append")
    ) != sorted(a + ".cache_append" for a in expected):
        raise ValueError("MLA cache addressing mismatch")
    storage_ids: set[str] = set()
    for i in indices:
        a = phase + f".layer.{i:03d}.attention"
        name = f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight"
        weight = checkpoint.entries.get(name)
        if (
            weight is None
            or weight.name != name
            or weight.shape != (heads * (nope + value), rank)
            or weight.dtype != "BF16"
        ):
            raise ValueError("kv_b checkpoint mismatch: " + a)
        dims = {
            "kv_b_weight": [rank, heads, nope + value],
            "w_uk.out": [heads, nope, rank],
            "w_uv.out": [heads, rank, value],
            "latent_kv.before": [1, history, entry],
            "kv_concat.out": [1, 1, entry],
            "cache_append.out": [1, history + 1, entry],
            "latent_kv_write.out": [1, history + 1, entry],
            "cache_read.out": [1, history + 1, entry],
            "q_concat.out": [1, 1, heads, entry],
            "query_format.out": [1, 1, heads, entry],
            "qk.out": [1, 1, heads, history + 1],
            "pv.out": [1, 1, heads, rank],
        }
        for suffix, shape in dims.items():
            tensor = tensors.get(a + "." + suffix)
            if tensor is None or tensor.shape.value != shape:
                raise ValueError("MLA shape mismatch: " + a + "." + suffix)
            if suffix.endswith(".out") and tensor.producer != tensor.id.removesuffix(".out"):
                raise ValueError("MLA producer mismatch: " + tensor.id)
        for suffix, consumers in {
            "kv_b_weight": ("w_uk", "w_uv"),
            "w_uk.out": ("q_absorb",),
            "w_uv.out": ("v_expand",),
            "latent_kv.before": ("cache_append",),
            "cache_append.out": ("latent_kv_write", "cache_read"),
            "q_concat.out": ("query_format",),
            "query_format.out": ("qk",),
            "cache_read.out": ("qk", "latent_values"),
            "pv.out": ("v_expand",),
        }.items():
            if sorted(tensors[a + "." + suffix].consumers) != sorted(
                a + "." + c for c in consumers
            ):
                raise ValueError("MLA consumer mismatch: " + a + "." + suffix)
        for group in (
            ("kv_b_weight", "w_uk.out", "w_uv.out"),
            ("latent_kv.before", "latent_kv_write.out"),
        ):
            if len({tensors[a + "." + s].storage_id for s in group}) != 1:
                raise ValueError("MLA logical alias mismatch: " + a)
            sid = tensors[a + "." + group[0]].storage_id
            if sid in storage_ids:
                raise ValueError("MLA storage shared across banks or layers")
            storage_ids.add(sid)
        layers.append(
            {
                "layer_index": i,
                "node_id": a,
                "weight": name,
                "header": checkpoint.files[weight.header].model_dump(mode="json"),
            }
        )
    return layers
