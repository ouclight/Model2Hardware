"""F08-C. Conditional NoPE BF16 format and cache-read evidence, outside product accounting."""

from collections import defaultdict
from pathlib import Path

from model2hardware.activation_conditions import verify_activation_conditions
from model2hardware.contracts import Artifact, Metric
from model2hardware.hybrid_conditions import verify_hybrid_conditions
from model2hardware.hybrid_layout import plan
from model2hardware.kimi3 import _layer_kinds
from model2hardware.linear_path_sources import addressing_sources, mla_memory_sources
from model2hardware.mla_activation import evidence
from model2hardware.mla_cache import INSERT, _rules
from model2hardware.operator_coverage import Row, load_reference
from model2hardware.snapshots import load_kimi3_sources

TARGETS = ("query_format", "cache_format", "cache_read")


def read_parts(history: int) -> dict[str, int]:
    """Unique active rows including this step, one page ID per page and one length."""
    if type(history) is not int or history < 0:
        raise ValueError("invalid history")
    tokens = history + 1
    pages = (tokens + 5759) // 5760
    return dict(
        tokens=tokens,
        pages=pages,
        kv_bytes=tokens * 576 * 2,
        page_id_bytes=pages * 4,
        length_bytes=4,
        credited_read_bytes=tokens * 1152 + pages * 4 + 4,
    )


def verify_credit(
    read: Metric, write: Metric, expected: int, written: int, *, partial: bool
) -> None:
    if (
        read.unit != "B"
        or write.unit != "B"
        or write.status != "known"
        or write.value != written
        or read.status != ("incomplete" if partial else "known")
        or read.value != (None if partial else expected)
        or read.known_subtotal != (expected if partial else None)
    ):
        raise ValueError("MLA credit mismatch")


def inspect_layers(data: Artifact, indices: list[int]) -> list[Row]:
    if data.analysis is None:
        raise ValueError("missing analysis")
    phase = data.scenario.id + ".decode"
    history = data.scenario.history_tokens
    parts = read_parts(history)
    nodes = {n.id: n for n in data.ir.nodes}
    ts = {t.id: t for t in data.ir.tensors}
    incoming: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, set[str]] = defaultdict(set)
    for t in ts.values():
        aliases[t.storage_id].add(t.id)
        for consumer in t.consumers:
            incoming[consumer].add(t.id)
    metrics: dict[tuple[str, str], Metric] = {
        (r.node_id, r.name): r.metric for r in data.analysis.metrics
    }
    targets = {k for k in nodes if k.endswith(tuple(".attention." + s for s in TARGETS))}
    credits = {
        "query_format": (0, 0),
        "cache_format": (0, 0),
        "cache_read": (parts["credited_read_bytes"], 0),
        "q_concat": (110592, 110592),
        "kv_concat": (1152, 0),
        "cache_append": (8, 0),
        "latent_kv_write": (0, 1152),
        "qk": (110592, 0),
        "latent_values": (0, 0),
        "pv": (0, 98496),
    }
    result = []
    rules = _rules(history)
    for index in indices:
        p = f"{phase}.layer.{index:03d}.attention."
        before = p + "latent_kv.before"
        after = p + "latent_kv_write.out"
        sid = p + "latent_kv.storage"
        if (
            aliases[sid] != {before, after}
            or ts[after].producer != p + "latent_kv_write"
            or incoming[p + "latent_kv_write"] != {p + "cache_append.out"}
        ):
            raise ValueError("invalid MLA state ownership")
        for tid, n in ((before, history), (after, history + 1)):
            t = ts[tid]
            if (
                t.storage_dtype.value != "BF16"
                or t.shape.value != [1, n, 576]
                or t.stored_shape.value != t.shape.value
            ):
                raise ValueError("invalid MLA cache format")
        refs = {"before": before, "metadata": phase + ".metadata.addressing.out"}
        for name, (op, args, shape) in rules.items():
            key = p + name
            t = ts[key + ".out"]
            if (
                nodes[key].operator != op
                or t.producer != key
                or t.shape.value != shape
                or incoming[key] != {refs.get(a, p + a + ".out") for a in args}
            ):
                raise ValueError("MLA edge or shape mismatch: " + key)
        for name, (read, write) in credits.items():
            verify_credit(
                metrics[p + name, "logical_read"],
                metrics[p + name, "logical_write"],
                read,
                write,
                partial=name == "cache_read",
            )
        for name, users in (
            ("query_format", ["qk"]),
            ("cache_format", ["cache_append"]),
            ("cache_read", ["qk", "latent_values"]),
        ):
            key = p + name
            targets.remove(key)
            out = ts[key + ".out"]
            if (
                nodes[key].support != "unsupported"
                or set(out.consumers) != {p + u for u in users}
                or any(
                    metrics[key, m].status != "unknown"
                    for m in ("macs", "flops", "special_operations")
                )
                or out.storage_dtype.value not in (None, "BF16")
            ):
                raise ValueError("changed MLA gap: " + key)
            cache = name == "cache_read"
            result.append(
                dict(
                    layer=index,
                    node_id=key,
                    kind=name,
                    input=next(iter(incoming[key])),
                    output=out.id,
                    product_support=nodes[key].support,
                    product_macs=metrics[key, "macs"].value,
                    product_flops=metrics[key, "flops"].value,
                    product_special_status=metrics[key, "special_operations"].status,
                    product_storage_dtype=out.storage_dtype.value,
                    conditional_dtype="BF16",
                    conditional_conversion_macs=0,
                    conditional_conversion_flops=0,
                    address_integer_operations=None if cache else "not_applicable",
                    product_read_status=metrics[key, "logical_read"].status,
                    product_read_bytes=metrics[key, "logical_read"].value,
                    product_write_bytes=metrics[key, "logical_write"].value,
                    cache_storage=sid if name != "query_format" else None,
                    **(parts if cache else dict.fromkeys(parts)),
                )
            )
    if targets or len(result) != 72:
        raise ValueError("unexpected MLA target coverage")
    return result


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, identity = load_reference(path)
    config = load_kimi3_sources(root).text_config
    kinds = _layer_kinds(config)
    mla = [i for i, (kind, _) in enumerate(kinds) if kind == "MLA"]
    kda = [i for i, (kind, _) in enumerate(kinds) if kind == "KDA"]
    if (
        mla != [*range(3, 92, 4), 92]
        or config.get("mla_use_nope") is not True
        or config.get("dsa_config")
        or config["kv_lora_rank"] != 512
        or config["qk_rope_head_dim"] != 64
        or config["num_attention_heads"] != 96
    ):
        raise ValueError("expected fixed NoPE K3")
    verify_activation_conditions(root)
    verify_hybrid_conditions(root)
    addressing_sources(root)
    sources = evidence(root)
    for source in sources:
        if source["path"].endswith("/nvidia/mla.py"):
            source["lines"] = [*source["lines"], (500, 516), (753, 811)]
        elif source["path"].endswith("/triton_decode_attention.py"):
            source["lines"] = [*source["lines"], (337, 449)]
        elif source["path"].endswith("/triton_mla.py"):
            source["lines"] = [*source["lines"], (321, 379)]
    native = next(r for r in mla_memory_sources(root)["files"] if r["path"] == INSERT)
    sources.append(
        dict(
            path=INSERT,
            sha256=native["sha256"],
            lines=[(123, 188), (303, 325), (668, 751), (1329, 1442)],
        )
    )
    case = plan(identity["history"] + 1, kda, mla)
    if (
        case["manager_block_tokens"] != 5760
        or case["request_blocks"] != 3 + read_parts(identity["history"])["pages"]
    ):
        raise ValueError("page geometry mismatch")
    rows = inspect_layers(data, mla)
    totals = {
        k: sum(r[k] for r in rows if r["kind"] == "cache_read")
        for k in ("kv_bytes", "page_id_bytes", "length_bytes", "credited_read_bytes")
    }
    return dict(
        scope="F08-C",
        **identity,
        sources=sources,
        evidence="docs/M2_F08_OPERATOR_COVERAGE_SPEC.md#6-f08-c",
        conditions=[
            "v7 single-token NoPE BF16, valid slot, single rank, Triton MLA",
            "no FP8, DSA, sliding window or multi-token expansion",
        ],
        unknown=[
            "compiled scale loads",
            "address and masking operations",
            "physical repeats and descriptor traffic",
        ],
        product_updated=False,
        summary=dict(format_count=48, cache_read_count=24, **totals),
        nodes=rows,
    )
