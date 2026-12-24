"""F03-C2: active latent KV state and two ordinary Triton MLA call boundaries."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod

from model2hardware.contracts import Evidence, KnownText, Metric, Shape, WorkloadIR
from model2hardware.mla_conditions import MLA_CASES_SHA256
from model2hardware.runtime_profile import MLA_SPEC, RuntimeBaseline
from model2hardware.source_ids import RUNTIME_COMMIT

FORMULA_VERSION = "m2-resource-4-mla-cache"
FORMULA = MLA_SPEC + "#3-c2-缓存与调用边界"
SOURCE = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/"
INSERT = "csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu"
DECODE = "vllm/v1/attention/ops/triton_decode_attention.py"
STATE = "vllm/v1/kv_cache_interface.py"
SCOPE = "MLA 仅计更新后有效 KV 一份，完整池、保留页、尾部空位及分配开销未知。"
METADATA = "页表、seq_lens 和 scale 的访问量未知，已知小计只含有效 KV。"


@dataclass(frozen=True)
class MLACachePlan:
    """Roots supplied by the checkpoint and topology verifier, never from reports."""

    roots: tuple[str, ...]
    history: int
    profile: RuntimeBaseline


def _rules(history: int) -> dict[str, tuple[str, tuple[str, ...], list[int]]]:
    # Expected logical edges, including the addressing control dependency.
    n = history + 1
    query = [1, 1, 96, 576]
    cache = [1, n, 576]
    scores = [1, 1, 96, n]
    reduced = [1, 1, 96, 1]
    return {
        "q_concat": ("concat", ("q_absorb", "q_shared"), query),
        "kv_concat": ("concat", ("kv_norm.affine", "kv_shared"), [1, 1, 576]),
        "cache_format": ("unexpanded.cache_format", ("kv_concat",), [1, 1, 576]),
        "cache_append": ("cache_append", ("before", "cache_format", "metadata"), cache),
        "latent_kv_write": ("state_write", ("cache_append",), cache),
        "query_format": ("unexpanded.query_format", ("q_concat",), query),
        "cache_read": ("unexpanded.cache_read", ("cache_append",), cache),
        "qk": ("batched_matmul", ("query_format", "cache_read"), scores),
        "score_scale": ("scale", ("qk",), scores),
        "valid_positions": ("valid_prefix_mask", ("score_scale",), scores),
        "softmax.max": ("reduce_max", ("valid_positions",), reduced),
        "softmax.shift": ("subtract", ("valid_positions", "softmax.max"), scores),
        "softmax.exp": ("exp", ("softmax.shift",), scores),
        "softmax.sum": ("reduce_sum", ("softmax.exp",), reduced),
        "softmax.divide": ("divide", ("softmax.exp", "softmax.sum"), scores),
        "latent_values": ("slice", ("cache_read",), [1, n, 512]),
        "pv": ("batched_matmul", ("softmax.divide", "latent_values"), [1, 1, 96, 512]),
    }


def _validate(ir: WorkloadIR, plan: MLACachePlan, occupied: set[str]) -> None:
    plan.profile.validate()
    if not plan.profile.is_mla or type(plan.history) is not int or plan.history < 0:
        raise ValueError("MLA cache requires a verified v3 scenario")
    tensors = {t.id: t for t in ir.tensors}
    nodes = {n.id: n for n in ir.nodes}
    storages = {s.id: s for s in ir.storages}
    roots = {k.removesuffix(".cache_append") for k in nodes if k.endswith(".cache_append")}
    if len(plan.roots) != 24 or len(roots) != 24 or set(plan.roots) != roots:
        raise ValueError("MLA cache layer coverage mismatch")
    inputs: dict[str, list[str]] = defaultdict(list)
    outputs: dict[str, list[str]] = defaultdict(list)
    aliases: dict[str, set[str]] = defaultdict(set)
    for tensor in ir.tensors:
        aliases[tensor.storage_id].add(tensor.id)
        for consumer in tensor.consumers:
            inputs[consumer].append(tensor.id)
        if tensor.producer is not None:
            outputs[tensor.producer].append(tensor.id)
    rules = _rules(plan.history)
    expected_users: dict[str, set[str]] = defaultdict(set)
    for key, (_, args, _) in rules.items():
        for arg in args:
            expected_users[arg].add(key)
    expected_users["pv"].add("v_expand")
    for root in plan.roots:
        prefix = root + "."
        sid = prefix + "latent_kv.storage"
        before = prefix + "latent_kv.before"
        after = prefix + "latent_kv_write.out"
        meta = root.rsplit(".layer.", 1)[0] + ".metadata.addressing.out"
        storage = storages.get(sid)
        if (
            root not in nodes
            or nodes[root].kind != "module"
            or nodes[root].parent_id != root.removesuffix(".attention")
            or storage is None
            or storage.category != "persistent_state"
            or storage.capacity.status != "unknown"
            or aliases[sid] != {before, after}
            or tensors[before].role != "state_input"
            or tensors[before].producer is not None
            or tensors[after].role != "state_output"
            or tensors[before].shape.value != [1, plan.history, 576]
            or tensors[before].consumers != [prefix + "cache_append"]
        ):
            raise ValueError("MLA cache state ownership conflict")
        for tid in (before, after):
            t = tensors[tid]
            if t.storage_dtype.value not in (None, "BF16") or (
                t.stored_shape.value is not None and t.stored_shape.value != t.shape.value
            ):
                raise ValueError("MLA state format conflict")
        for name, shape in {
            "q_absorb": [1, 1, 96, 512],
            "q_shared": [1, 1, 96, 64],
            "kv_norm.affine": [1, 1, 512],
            "kv_shared": [1, 1, 64],
        }.items():
            operand = tensors.get(prefix + name + ".out")
            if (
                operand is None
                or operand.shape.value != shape
                or operand.producer != prefix + name
                or operand.storage_dtype.value not in (None, "BF16")
            ):
                raise ValueError("MLA concat operand mismatch")
        for name, (operator, args, dims) in rules.items():
            key = prefix + name
            node = nodes.get(key)
            out = tensors.get(key + ".out")
            parent = root + ".softmax" if name.startswith("softmax.") else root
            support = "unsupported" if operator.startswith("unexpanded.") else "represented"
            expected = [
                before if a == "before" else meta if a == "metadata" else prefix + a + ".out"
                for a in args
            ]
            if (
                key in occupied
                or node is None
                or node.kind != "operator"
                or node.parent_id != parent
                or node.operator != operator
                or node.support != support
                or sorted(inputs[key]) != sorted(expected)
                or outputs[key] != [key + ".out"]
                or out is None
                or out.shape.value != dims
                or (name != "latent_kv_write" and out.role != "intermediate")
                or (
                    name
                    in {
                        "q_concat",
                        "query_format",
                        "kv_concat",
                        "cache_format",
                        "cache_append",
                        "cache_read",
                        "pv",
                    }
                    and out.storage_dtype.value not in (None, "BF16")
                )
                or sorted(out.consumers) != sorted(prefix + c for c in expected_users[name])
            ):
                raise ValueError("MLA cache member, edges or access plan conflict: " + key)


def compile_mla_cache(
    ir: WorkloadIR, plan: MLACachePlan, occupied: set[str]
) -> tuple[dict[str, str], dict[str, tuple[Metric, Metric]]]:
    """Validate all layers before binding active state. No page, SM or pool default."""
    _validate(ir, plan, occupied)
    tensors = {t.id: t for t in ir.tensors}
    storages = {s.id: s for s in ir.storages}
    nodes = {n.id: n for n in ir.nodes}
    notes = {}
    metrics = {}
    rules = _rules(plan.history)
    entry = 576 * 2
    query = 96 * entry
    active = (plan.history + 1) * entry

    def proof(source: str, explanation: str) -> Evidence:
        return Evidence(
            status="conditional",
            reference=SOURCE + source,
            explanation=explanation,
            assumptions=[
                "B=TP=DCP=1，普通单步 NoPE，Triton MLA，BF16，非负 INT64 slot 命中可见末项。",
                f"profile SHA-256={plan.profile.sha256}",
                f"MLA 条件及固定来源收据清单 SHA-256={MLA_CASES_SHA256}",
            ],
        )

    def amount(source: str, explanation: str, size: int, unknown: str | None = None) -> Metric:
        return Metric(
            value=size if unknown is None else None,
            unit="B",
            status="known" if unknown is None else "incomplete",
            reason=unknown,
            known_subtotal=size if unknown is not None else None,
            formula_ref=FORMULA,
            evidence=proof(source, explanation),
        )

    # A slot and LSE are runtime-only. No invented semantic tensor or parent charge.
    insert = {
        "q_concat": (query, query, "96 × (512+64) BF16 查询分量 → packed 查询"),
        "kv_concat": (entry, 0, "512+64 BF16 分量，不独立写拼接临时量"),
        "cache_format": (0, 0, "同类型 BF16 无独立转换"),
        "cache_append": (8, 0, "slot_mapping[0] INT64，不读写历史前缀"),
        "latent_kv_write": (0, entry, "仅写当前槽 576 个 BF16 元素"),
        "query_format": (0, 0, "同类型 BF16 无独立转换"),
    }
    decode = {
        "cache_read": (active, 0, f"{plan.history + 1} × 576 × 2 B，含当前槽。" + METADATA),
        "qk": (query, 0, "读取 packed 查询，KV 归 cache_read"),
        "pv": (0, 96 * 512 * 2 + 96 * 2, "latent 输出 98304 B + 运行时 LSE 192 B，DCP=1"),
    }
    internal = {
        name: (0, 0, "调用内部复用，无独立边界访问")
        for name in (
            "score_scale",
            "valid_positions",
            "latent_values",
            "softmax.max",
            "softmax.shift",
            "softmax.exp",
            "softmax.sum",
            "softmax.divide",
        )
    }
    decode.update(internal)
    if set(insert) & set(decode) or set(insert) | set(decode) != set(rules):
        raise ValueError("incomplete or duplicate MLA boundary coverage")
    for root in plan.roots:
        sid = root + ".latent_kv.storage"
        scope = (
            "MLA 层仅计更新后有效 KV 一份，尾页余量归 Decode 阶段，完整池和分配开销未知。"
            if plan.profile.is_hybrid
            else SCOPE
        )
        notes[sid] = scope
        capacity = amount(STATE, f"更新后 {plan.history + 1} × 576 × 2 B。" + scope, active, scope)
        storages[sid].capacity = capacity
        for suffix in ("latent_kv.before", "latent_kv_write.out"):
            tensor = tensors[root + "." + suffix]
            shape = tensor.shape.value
            assert shape is not None
            tensor.storage_dtype = KnownText(value="BF16", reason=None)
            tensor.stored_shape = Shape(value=shape.copy(), reason=None)
            for old in tensor.evidence:
                if old.explanation == "逻辑维度来自配置/调用边界；物理格式仍待核验。":
                    old.explanation = (
                        "逻辑维度来自配置/调用边界；BF16 仅描述活动状态，物理分页仍未知。"
                    )
            tensor.evidence.append(
                proof(
                    STATE,
                    f"BF16 活动视图 {shape}，{prod(shape) * 2} B；前后共享 storage，非物理池形状。",
                )
            )
        writer = nodes[root + ".latent_kv_write"]
        previous = "写回跨步状态；物理存储格式待核验"
        if writer.label == previous:
            writer.label = "写回 MLA 当前槽；BF16 有效数据，完整池未知"
            for old in writer.evidence:
                if old.explanation == previous:
                    old.explanation = writer.label
        nodes[root].evidence.append(capacity.evidence)
        for name in rules:
            key = root + "." + name
            source = INSERT if name in insert else DECODE
            read, write, detail = insert[name] if name in insert else decode[name]
            region = "mla_insert" if source == INSERT else "mla_decode"
            note = (
                f"region={root}.{region}; owner={key}; {detail}。"
                "仅计调用边界一次，内部零不表示无计算；不累计分组重复加载、"
                "分片工作区和初始化，不是 HBM 实测。"
            )
            metrics[key] = (
                amount(source, note, read, METADATA if name == "cache_read" else None),
                amount(source, note, write),
            )
    return notes, metrics


def check_slot_address(
    history: int,
    page_tokens: int,
    table: tuple[int, ...],
    slot: int,
    page_stride: int,
    token_stride: int,
) -> int:
    """Check a concrete dense BF16 example. The product has no physical page table."""
    if (
        any(
            type(x) is not int or x < 0
            for x in (history, page_tokens, slot, page_stride, token_stride)
        )
        or not page_tokens
        or page_tokens % 16
        or token_stride < 576
        or page_stride < (page_tokens - 1) * token_stride + 576
    ):
        raise ValueError("invalid Triton MLA slot or strides")
    page, offset = divmod(history, page_tokens)
    active = table[: page + 1]
    if (
        len(active) != page + 1
        or any(type(x) is not int or x < 0 for x in active)
        or len(set(active)) != len(active)
        or divmod(slot, page_tokens) != (active[-1], offset)
    ):
        raise ValueError("invalid MLA page table or slot mapping")
    return active[-1] * page_stride + offset * token_stride
