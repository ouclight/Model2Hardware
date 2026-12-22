"""F03-B static memory cases. No model execution or selection of hardware."""

import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from model2hardware.contracts import Artifact
from model2hardware.linear_path_sources import mla_memory_sources
from model2hardware.mla_analysis import audit_mla, selector_case, triton_scratch
from model2hardware.snapshots import _checked_path, _read_verified

_RECEIPT = Path("evals/m2/flashinfer_mla_sources.json")
_DIGEST = "dfdefb0669459ec5ec3bfb68fa9a87b9275a32e2a81b65db64702e0002eee2e2"


def verify_flashinfer(path: Path) -> dict[str, Any]:
    """Inspect the pinned distribution as data only. Never install or extract it."""
    raw = _read_verified(_RECEIPT, _DIGEST, 16384)
    receipt: dict[str, Any] = json.loads(raw)
    with _checked_path(path).open("rb") as stream:
        if stream.seek(0, 2) != receipt["bytes"]:
            raise ValueError("unexpected FlashInfer wheel size")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("unexpected FlashInfer wheel digest")
        with ZipFile(stream) as wheel:
            for name, expected in receipt["files"].items():
                if hashlib.sha256(wheel.read(name)).hexdigest() != expected:
                    raise ValueError("unexpected FlashInfer source")
    return receipt


def _ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def page_case(tokens: int, page: int, entry_bytes: int, heads: int) -> dict[str, Any]:
    """Hypothetical equal framework and kernel pages, no cross-request sharing."""
    if any(type(x) is not int or x < 1 for x in (tokens, page, entry_bytes, heads)):
        raise ValueError("invalid cache geometry")
    count = _ceil(tokens, page)
    gates = selector_case(heads, page)
    return {
        "tokens_per_page": page,
        "pages_per_layer": count,
        "last_token_page_index": count - 1,
        "last_token_offset": (tokens - 1) % page,
        "unused_tail_B": (count * page - tokens) * entry_bytes,
        "page_payload_B": page * entry_bytes,
        "triton_block_gate": gates["triton_block_gate"],
        "flashinfer_block_gate": gates["flashinfer_block_gate"],
        "cute_monolithic_head_page_gate": heads <= 128 and page != 1 and 128 % page == 0,
    }


def triton_case(
    tokens: int, max_seq_len: int, sm_count: int, heads: int, rank: int
) -> dict[str, int]:
    """Single valid row. Masked lanes and empty splits do not touch cache or Mid_O."""
    scratch = triton_scratch(max_seq_len, sm_count, heads, rank)
    if type(tokens) is not int or not 1 <= tokens <= max_seq_len:
        raise ValueError("invalid visible length")
    width = _ceil(tokens, scratch["splits"])
    active = _ceil(tokens, width)
    mid = 4 * heads * (rank + 1) * active
    return {
        **scratch,
        "split_width": width,
        "nonempty_splits": active,
        "head_groups": _ceil(heads, 16),
        "mid_write_B": mid,
        "mid_read_B": mid,
        "manager_aligned_request_B": _ceil(scratch["logits_B"], 256) * 256,
        "output_write_B": heads * rank * 2,
        "lse_write_B": heads * 2,
    }


def audit_memory(artifact: Artifact, wheel: Path, root: Path = Path("sources")) -> dict[str, Any]:
    external = verify_flashinfer(wheel)
    sources = mla_memory_sources(root)
    report = audit_mla(artifact, root)
    tokens = report["summary"]["history"] + 1
    heads = report["selector"]["num_heads"]
    rank = 512
    # This is a lower bound for the uncapped case, not an assumed device.
    ideal = 1 << (max(1, tokens // 512) - 1).bit_length()
    min_sm = _ceil(ideal, 2)
    case = triton_case(tokens, tokens, min_sm, heads, rank)
    entry = report["layers"][0]["cache_insert_B"]
    for row in report["layers"]:
        query = row["packed_query_B"]
        visible = row["cache_active_after_B"]
        if (heads, entry, query, visible) != (96, 1152, 110592, tokens * entry):
            raise ValueError("unexpected F03-B dense geometry")
        row.update(
            concat_read_including_slot_B=query + entry + 8,
            concat_write_including_insert_B=query + entry,
            triton_unique_cache_read_B=visible,
            triton_grouped_cache_load_B=visible * case["head_groups"],
            triton_query_read_B=query,
            triton_mid_write_uncapped_B=case["mid_write_B"],
            triton_mid_read_uncapped_B=case["mid_read_B"],
            triton_output_write_B=case["output_write_B"],
            triton_lse_write_B=case["lse_write_B"],
            cold_shared_kv_b_payload_B=row["uk_operand_B"] + row["uv_operand_B"],
        )
    report.update(
        purpose="f03b_dense_mla_memory_cases_v1",
        memory_sources=sources,
        flashinfer_sources=external,
        page_cases=[page_case(tokens, p, entry, heads) for p in (16, 32, 64, 96, 128)],
        triton={
            "selected": False,
            "uncapped_case": {"minimum_sm_count": min_sm, "max_seq_len": tokens, **case},
            "manager_reservation_B": None,
            "metadata_read_B": None,
            "peak_B": None,
        },
        flashinfer={
            "selected": False,
            "requested_backend": "cute-dsl",
            "default_impl_without_special_features": "monolithic",
            "cutlass_dsl_requirement": ">=4.8.0",
            "installed_compatible": None,
            "cache_read_B": None,
            "workspace_used_B": None,
        },
        cold_kv_b_views={
            "base_shape": [24576, 512],
            "uk_t": {"shape": [96, 128, 512], "stride": [131072, 512, 1], "offset": 0},
            "uv": {"shape": [96, 512, 128], "stride": [131072, 1, 512], "offset": 65536},
            "additional_view_payload_B": 0,
        },
    )
    report["assumptions"].extend(
        [
            "Conditional cases only, never sum grouped loads with unique bytes.",
            "NoPE BF16 concat, valid INT64 slot matches the last page-table entry and offset.",
            "Assume equal framework and kernel pages, no prefix sharing or padding.",
            "Grouped MLA, seq_len=S+1. Mid_O assumes max_seq_len=S+1 and 2*SM>=ideal.",
            "Stage-2 stores exclude zeros initialization. No claim about HBM transactions.",
            "Cold unquantized contiguous BF16 kv_b, same dtype, new parameters, no gather.",
        ]
    )
    for key in (
        "triton_unique_cache_read_B",
        "triton_grouped_cache_load_B",
        "cold_shared_kv_b_payload_B",
    ):
        report["summary"][key] = sum(row[key] for row in report["layers"])
    return report
