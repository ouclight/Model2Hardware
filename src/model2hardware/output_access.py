"""F04-I04: BF16 logits passthrough and two-stage greedy on the verified v4 path."""

from collections import Counter
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Evidence, KnownText, WorkloadIR
from model2hardware.output_conditions import BLOCK, EPS, H, V, check_output
from model2hardware.resource_analysis import Access, AccessPlan
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_profile import SEMANTICS_SPEC, RuntimeBaseline
from model2hardware.semantics_conditions import SEMANTICS_MANIFEST_SHA256
from model2hardware.source_ids import RUNTIME_COMMIT

FORMULA_VERSION = "m2-resource-8-decode-output"
FORMULA = SEMANTICS_SPEC + "#33-输出链"
BASE = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/vllm/"
MODEL = BASE + "models/kimi_k3/nvidia/model.py"
SAMPLER = BASE + "v1/worker/gpu/sample/gumbel.py"
PROCESSOR = BASE + "model_executor/layers/logits_processor.py"


def apply_output(
    ir: WorkloadIR,
    phase: str,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    profile: RuntimeBaseline,
    specs: dict[str, OperatorSpec],
    plans: dict[str, AccessPlan],
) -> None:
    profile.validate()
    if (
        not profile.is_semantics
        or config.get("hidden_size") != H
        or config.get("vocab_size") != V
        or config.get("rms_norm_eps") != EPS
        or config.get("head_dtype") is not None
        or type(config.get("logit_scale", 1.0)) not in (int, float)
        or config.get("logit_scale", 1.0) != 1.0
        or config.get("final_logit_softcapping") is not None
    ):
        raise ValueError("outside v4 BF16 output case")
    rows = check_output(ir, phase, checkpoint, None, specs=specs)
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    aliases = Counter(t.storage_id for t in ir.tensors)
    x = phase + ".final_attnres.cast_back.out"
    norm = phase + ".output.final_norm."
    head = phase + ".lm_head.projection"
    post = phase + ".logits_processing.unexpanded"
    sample = phase + ".sampling.argmax"
    for row in rows:
        key = row["node"]
        if key in plans:
            raise ValueError("duplicate output access: " + key)
    weights = {norm + "weight", head + ".weight"}
    outputs = {r["node"] + ".out" for r in rows}
    roots = tuple(
        phase + "." + key + "." for key in ("output", "lm_head", "logits_processing", "sampling")
    )
    if (
        len(stores) != len(ir.storages)
        or {k for k in tensors if k.startswith(roots)} != outputs | weights
        or {k for k in stores if k.startswith(roots)}
        != {key + ".storage" for key in outputs | weights}
    ):
        raise ValueError("unexpected output tensor or copy")
    for name in sorted(outputs | weights | {x}):
        t = tensors[name]
        if (
            t.storage_id != name + ".storage"
            or t.storage_id not in stores
            or stores[t.storage_id].category != ("weight" if name in weights else "activation")
            or aliases[t.storage_id] != 1
            or t.storage_dtype.value is not None
        ):
            raise ValueError("unexpected output storage: " + name)

    def proof(url: str, note: str) -> Evidence:
        return Evidence(
            status="conditional",
            reference=url,
            explanation=note,
            assumptions=[
                "普通 V1，TP=1，最终 Norm 同型输出，BF16 头无覆盖或额外处理，"
                "temperature=0，无 NaN。",
                f"profile SHA-256={profile.sha256}",
                f"F04 条件及固定源码收据 SHA-256={SEMANTICS_MANIFEST_SHA256}",
            ],
        )

    pending: dict[str, AccessPlan] = {}

    def add(
        key: str, url: str, note: str, reads: tuple[Access, ...], writes: tuple[Access, ...]
    ) -> None:
        pending[key] = AccessPlan(note, url, reads, writes, FORMULA)

    y = norm + "affine.out"
    raw = head + ".out"
    logits = post + ".out"
    token = sample + ".out"
    add(
        norm + "square",
        MODEL,
        "compute_logits 只调用一次最终 RMSNorm，输入为选中 BF16 行。",
        (Access(x, H * 2), Access(x, None, "行选择与内部访问未知")),
        (Access(norm + "square.out", None, "内部物化未知"),),
    )
    add(
        norm + "affine",
        MODEL,
        "最终 Norm 按 BF16 输出计一次，内部临时访问未知。",
        (
            Access(norm + "weight", None, "权重读取未知"),
            Access(norm + "normalize.out", None, "内部读取未知"),
        ),
        (Access(y, H * 2),),
    )
    add(
        head,
        MODEL,
        "无偏置 BF16 输出头，词表无填充，无 gather。",
        (Access(y, H * 2), Access(head + ".weight", None, "运行时权重读取未知")),
        (Access(raw, V * 2),),
    )
    add(post, PROCESSOR, "无额外处理，BF16 logits 同址透传，无整行副本。", (), ())
    blocks = V // BLOCK
    # Block scratch is internal to the semantic argmax, never persistent storage.
    add(
        sample,
        SAMPLER,
        "BF16 加载转 FP32。160 块各写 FP32 最大值和 INT64 ID，"
        "再读全部最大值和一个胜出 ID，写 INT64 结果。并列按固定参考取最小 ID，NaN 未知。",
        (Access(logits, V * 2 + blocks * 4 + 8), Access(logits, None, "采样元数据读取未知")),
        (Access(token, blocks * (4 + 8) + 8),),
    )

    node = nodes[post]
    node.operator = "identity"
    node.support = "represented"
    node.unsupported_reason = None
    node.label = "BF16 logits 同址透传"
    old = tensors[logits].storage_id
    tensors[logits].storage_id = tensors[raw].storage_id
    ir.storages = [s for s in ir.storages if s.id != old]
    for key, plan in pending.items():
        evidence = proof(plan.source, plan.policy)
        if key == post:
            node.evidence = [evidence]
        else:
            nodes[key].evidence.append(evidence)
    for name, url in ((x, MODEL), (y, MODEL), (raw, MODEL), (logits, PROCESSOR), (token, SAMPLER)):
        dtype = "INT64" if name == token else "BF16"
        tensors[name].storage_dtype = KnownText(value=dtype, reason=None)
        tensors[name].evidence.append(proof(url, f"输出链边界存储 {dtype}，不推断累加精度。"))
    check_output(ir, phase, checkpoint, None, specs=specs, passthrough=True)
    plans.update(pending)
