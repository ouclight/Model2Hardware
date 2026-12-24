"""F06-I04: reconcile all index credits and charge MLA page IDs and lengths once."""

from model2hardware.contracts import GraphNode, Metric
from model2hardware.hybrid_conditions import HYBRID_MANIFEST_SHA256
from model2hardware.hybrid_layout import Row, plan
from model2hardware.mla_cache import METADATA, MLACachePlan
from model2hardware.runtime_profile import HYBRID_SPEC

FORMULA_VERSION = "m2-resource-14-addressing-consumer"
FORMULA = HYBRID_SPEC + "#4-每步有效行动态字段"
LABEL = "Triton MLA 已计有效 KV、页号和序列长度读取。其余寻址开销未知。"
REASON = "仅计有效 KV、INT32 页号和序列长度。scale、静态描述符及其他访问未知。"


def verify_metric(metric: Metric, expected: int | None, *, partial: bool = False) -> None:
    status = "incomplete" if partial else "unknown" if expected is None else "known"
    if (
        metric.unit != "B"
        or metric.status != status
        or metric.value != (None if partial else expected)
        or metric.known_subtotal != (expected if partial else None)
    ):
        raise ValueError("unexpected v5 addressing or state credit")


def consumer_rows(
    phase: str,
    tokens: int,
    case: Row,
    metrics: dict[tuple[str, str], Metric],
    controls: list[str],
    *,
    producer_charged: bool = False,
) -> list[Row]:
    """Verify the original state and index charges before computing any differences."""
    page = case["manager_block_tokens"]
    if type(tokens) is not int or tokens <= 0 or page != 5760 or case["selected"] is not False:
        raise ValueError("unsupported addressing case")
    pages = (tokens + page - 1) // page
    expected_controls = []
    rows = []

    def check(owner: str, read: int | None, write: int | None, *, partial: bool = False) -> None:
        for direction in ("logical_read", "logical_write"):
            key = (owner, direction)
            if key not in metrics:
                raise ValueError("missing v5 boundary: " + owner)
            if direction == "logical_read":
                verify_metric(metrics[key], read, partial=partial)
            else:
                verify_metric(metrics[key], write)

    def add(owner: str, boundary: str, field: str, size: int, credited: bool) -> None:
        rows.append(
            dict(
                owner=owner,
                boundary=boundary,
                field=field,
                direction="read",
                size_bytes=size,
                credited_bytes=size if credited else 0,
            )
        )

    producer = phase + ".metadata.addressing"
    if producer_charged:
        for direction, base in (("logical_read", 84), ("logical_write", 44)):
            if (producer, direction) not in metrics:
                raise ValueError("missing producer charge")
            verify_metric(metrics[producer, direction], base + 4 * (3 + pages), partial=True)
    else:
        check(producer, None, None)
    for group in case["groups"]:
        kda = group["kind"] == "KDA"
        if group["kind"] not in ("KDA", "MLA") or group["request_blocks"] != (1 if kda else pages):
            raise ValueError("unexpected block count")
        for i in group["layers"]:
            prefix = f"{phase}.layer.{i:03d}.attention."
            if kda:
                expected_controls.append(prefix + "convolution.window")
                for name, writer, boundary, state in (
                    ("convolution.window", "conv_history_write", "causal_conv1d_update", 221184),
                    (
                        "recurrence.state_float",
                        "recurrent_write",
                        "fused_recurrent_kda_packed_decode",
                        6291456,
                    ),
                ):
                    check(prefix + name, state + 4, 0)
                    check(prefix + writer, 0, state)
                    add(prefix + name, boundary, "state_indices", 4, True)
            else:
                expected_controls.append(prefix + "cache_append")
                check(prefix + "cache_append", 8, 0)
                check(prefix + "latent_kv_write", 0, 1152)
                check(prefix + "cache_read", tokens * 1152, 0, partial=True)
                add(prefix + "cache_append", "mla_insert", "slot_mappings", 8, True)
                add(
                    prefix + "cache_read",
                    "decode_attention_fwd",
                    "input_block_tables",
                    4 * pages,
                    False,
                )
                add(prefix + "cache_read", "decode_attention_fwd", "seq_lens", 4, False)
    if len(set(expected_controls)) != 93 or sorted(expected_controls) != sorted(controls):
        raise ValueError("unexpected metadata control dependencies")
    return rows


def apply_consumers(
    phase: str,
    cache: MLACachePlan,
    nodes: dict[str, GraphNode],
    regions: dict[str, tuple[Metric, Metric]],
    controls: list[str],
) -> None:
    """Validate the original boundaries before replacing any leaf metrics."""
    cache.profile.validate()
    mla = [*range(3, 92, 4), 92]
    if (
        not cache.profile.is_hybrid
        or type(cache.history) is not int
        or cache.history < 0
        or cache.roots != tuple(f"{phase}.layer.{i:03d}.attention" for i in mla)
    ):
        raise ValueError("unexpected v6 consumer layout")
    tokens = cache.history + 1
    case = plan(tokens, [i for i in range(93) if i not in mla], mla)
    metrics = {
        (key, direction): metric
        for key, pair in regions.items()
        for direction, metric in zip(("logical_read", "logical_write"), pair, strict=True)
    }
    rows = consumer_rows(phase, tokens, case, metrics, controls, producer_charged=True)
    fields = {(r["owner"], r["field"]): r["size_bytes"] for r in rows if not r["credited_bytes"]}
    pages = case["request_blocks"] - 3
    if len(rows) != 210 or len(fields) != 48 or sum(r["credited_bytes"] for r in rows) != 744:
        raise ValueError("consumer coverage or index credit mismatch")

    replacements = {}
    for root in cache.roots:
        key = root + ".cache_read"
        node = nodes.get(key)
        old_read, old_write = regions[key]
        if (
            node is None
            or node.parent_id != root
            or node.support != "unsupported"
            or node.operator != "unexpanded.cache_read"
            or old_read.reason != METADATA
            or fields.get((key, "input_block_tables")) != pages * 4
            or fields.get((key, "seq_lens")) != 4
        ):
            raise ValueError("unexpected MLA addressing boundary")
        read, write = old_read.model_copy(deep=True), old_write.model_copy(deep=True)
        read.known_subtotal = tokens * 1152 + 4 * pages + 4
        read.formula_ref = FORMULA
        read.reason = REASON
        read.evidence.explanation = (
            f"{key} 每次 decode_attention_fwd 读取有效 KV {tokens} × 1152 B，"
            f"input_block_tables {pages} × 4 B，seq_lens 1 × 4 B。{REASON}"
        )
        read.evidence.assumptions.extend(
            [
                f"F06 条件 SHA-256={HYBRID_MANIFEST_SHA256}",
                "每次调用按唯一字段计量，不乘头数或分段数。未计物理重复加载。",
            ]
        )
        write.evidence.explanation = f"{key} 仅读取缓存，当前槽写入归 latent_kv_write。"
        replacements[key] = (read, write)

    for key in replacements:
        target = nodes[key]
        for item in target.evidence:
            if item.explanation == target.unsupported_reason:
                item.explanation = LABEL
        target.label = target.unsupported_reason = LABEL
    regions.update(replacements)
