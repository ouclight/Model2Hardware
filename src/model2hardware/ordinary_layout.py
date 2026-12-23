"""F05-B: conditional base parameters and existing charges. Never updates the artifact."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.expert_layout import audit as expert_audit
from model2hardware.linear_path_sources import ordinary_layout_sources
from model2hardware.parameter_layout import (
    KNOWN,
    READ_OWNERS,
)
from model2hardware.parameter_layout import (
    check_config as check_config,
)
from model2hardware.parameter_layout import (
    layout as layout,
)
from model2hardware.scenarios import CONFIG_RELATIVE_PATH, CONFIG_SHA256
from model2hardware.snapshots import _read_verified


def reconcile(artifact: Artifact, rows: list[dict[str, Any]], expert_stores: set[str]) -> None:
    """Cross-check the v4 ledger. Never count activations in parameter reads."""
    assert artifact.analysis is not None
    tensors = {t.id: t for t in artifact.ir.tensors}
    stores = {s.id: s for s in artifact.ir.storages if s.category == "weight"}
    alias: dict[str, set[str]] = defaultdict(set)
    for t in tensors.values():
        alias[t.storage_id].add(t.id)
    reads = {m.node_id: m.metric for m in artifact.analysis.metrics if m.name == "logical_read"}
    claimed = set()
    for row in rows:
        family = row["family"]
        existing = family in KNOWN
        payload = row["payload_bytes"]
        credited = 0
        owners = []
        for key in row["tensors"]:
            t = tensors[key]
            sid = key + ".storage"
            expected = {key}
            if family == "kv_b_proj":
                prefix = key.removesuffix("kv_b_weight")
                expected.update([prefix + "w_uk.out", prefix + "w_uv.out"])
            if (
                sid in claimed
                or t.storage_id != sid
                or alias[sid] != expected
                or t.producer is not None
            ):
                raise ValueError("unexpected weight alias: " + key)
            claimed.add(sid)
            capacity = stores[sid].capacity
            if (
                capacity.status != ("known" if existing else "unknown")
                or capacity.value != (payload if existing else None)
                or t.storage_dtype.value != (row["dtype"] if existing else None)
            ):
                raise ValueError("weight capacity or type mismatch: " + key)
            if family in ("conv1d", "kda_norm"):
                extra = key.removesuffix(".weight") + ".runtime.decode_weight"
                copy = stores[extra].capacity
                if copy.status != "known" or copy.value != 0 or alias[extra]:
                    raise ValueError("unexpected decode copy")
                claimed.add(extra)
            if family == "kv_b_proj":
                prefix = key.removesuffix("kv_b_weight")
                if sorted(t.consumers) != [prefix + "w_uk", prefix + "w_uv"]:
                    raise ValueError("unexpected absorbed bank consumers")
                for view, op, activation in (
                    ("w_uk", "q_absorb", 24576),
                    ("w_uv", "v_expand", 98304),
                ):
                    owner = prefix + op
                    if (
                        reads[prefix + view].value != 0
                        or tensors[prefix + view + ".out"].consumers != [owner]
                        or reads[owner].value != payload // 2 + activation
                    ):
                        raise ValueError("incorrect MLA read attribution")
                    owners.append(owner)
                    credited += payload // 2
            else:
                if len(t.consumers) != 1:
                    raise ValueError("unexpected consumer count: " + key)
                owner = t.consumers[0]
                m = reads[owner]
                subtotal = m.value if m.value is not None else m.known_subtotal or 0
                if existing:
                    suffix, op = READ_OWNERS[family]
                    if (
                        owner != key.removesuffix(suffix) + op
                        or m.status != ("incomplete" if family == "dt_bias" else "known")
                        or subtotal != payload
                    ):
                        raise ValueError("unexpected parameter read: " + key)
                    owners.append(owner)
                    credited += payload
                elif subtotal != (14336 if family == "lm_head" else 0) or m.value is not None:
                    raise ValueError("unexpected prior read: " + key)
        row.update(
            v4_capacity_bytes=payload if existing else None,
            v4_read_owners=owners,
            v4_read_credit_bytes=credited,
        )
    if claimed & expert_stores or claimed | expert_stores != set(stores):
        raise ValueError("unaccounted v4 parameter or copy")


def audit(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    return _from_inventory(artifact, root, expert_audit(artifact, root))


def _from_inventory(artifact: Artifact, root: Path, prior: dict[str, Any]) -> dict[str, Any]:
    config = json.loads(_read_verified(root / CONFIG_RELATIVE_PATH, CONFIG_SHA256, 65536))[
        "text_config"
    ]
    check_config(config)
    rows = layout(prior["scenario"] + ".decode", prior["inventory"])
    experts = [r for r in prior["inventory"] if ".block_sparse_moe.experts." in r["source"]]
    reconcile(artifact, rows, {r["tensor"] + ".storage" for r in experts})
    families: Counter[str] = Counter()
    for row in rows:
        families[row["family"]] += row["payload_bytes"]
    summary = dict(
        parameters=len(rows),
        checkpoint_entries=sum(len(r["sources"]) for r in rows),
        checkpoint_bytes=sum(r["checkpoint_bytes"] for r in rows),
        base_payload_bytes=sum(families.values()),
        v4_capacity_bytes=sum(r["v4_capacity_bytes"] or 0 for r in rows),
        v4_read_credit_bytes=sum(r["v4_read_credit_bytes"] for r in rows),
        runtime_total_bytes=None,
        logical_weight_read_bytes=None,
        loading_peak_bytes=None,
    )
    if (
        summary["checkpoint_bytes"] + sum(r["checkpoint_bytes"] for r in experts)
        != prior["summary"]["text_checkpoint_bytes"]
    ):
        raise ValueError("text weight reconciliation failed")
    return dict(
        scope="f05_b_conditional_base_parameters_only",
        provenance={
            k: prior[k]
            for k in (
                "model_commit",
                "runtime_commit",
                "manifest_sha256",
                "profile_sha256",
                "input_formula",
                "scenario",
                "history_tokens",
                "target_tokens_per_second",
                "checkpoint_sha256",
            )
        },
        config_sha256=CONFIG_SHA256,
        gate_evidence=ordinary_layout_sources(root),
        assumptions=[
            "Fixed v4, plain BF16 default construction, TP=PP=1, no extra overrides or ties",
            "Successful cold load, no additional quantization, no custom parameter substitution",
            "Base payload only; no new reads, temporary or extra copies charged",
        ],
        summary=summary,
        bytes_by_family=dict(families),
        parameters=rows,
    )
