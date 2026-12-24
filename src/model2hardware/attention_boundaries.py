"""F07-I04 activation increments on top of verified KDA and MLA regions."""

from collections import Counter, defaultdict
from typing import Any

from model2hardware.activation_boundaries import Event, apply_event, increment
from model2hardware.attention_flow import additions, plan
from model2hardware.contracts import Metric, WorkloadIR
from model2hardware.runtime_profile import RuntimeBaseline
from model2hardware.snapshots import RUNTIME_RECURRENCE
from model2hardware.source_ids import RUNTIME_COMMIT

FORMULA_VERSION = "m2-resource-17-activation-attention"
RECURRENCE_RULE = "docs/M2_F02_CONVOLUTION_SPEC.md#3-区域与唯一归属"
COPY = "recurrence.cast_back"
RECURRENT = {
    "recurrence.gate_bias": ("add", 49152, "raw_g 门输入"),
    "recurrence.beta_sigmoid": ("sigmoid", 0, "raw_beta 输入"),
    COPY: ("cast", 0, "递推内部读 0 B，临时输出写 24576 B，runtime.copy_to_core 读写各 24576 B"),
}
KDA = {
    "q_proj": ("matmul", 176160768, "合并 Q/K/V/G/F_a 与 beta 投影，单次读取输入"),
    "f_b_proj": ("matmul", 3145728, "门控低秩升维"),
    **RECURRENT,
    "o_proj": ("matmul", 176160768, "门控后输出投影"),
}
MLA = {
    "q_a_proj": ("matmul", 22020096, "合并 Q/KV 投影，与 gate 分开读取输入"),
    "g_proj": ("matmul", 176160768, "独立 gate 投影"),
    "q_norm.affine": ("multiply", 3072, "Q 归一化"),
    "kv_norm.affine": ("multiply", 1024, "KV 归一化"),
    "q_b_proj": ("matmul", 56623104, "Q 升维投影"),
    "output_sigmoid": ("sigmoid", None, "单独物化 sigmoid"),
    "gate_mul": ("multiply", None, "门控乘法"),
    "o_proj": ("matmul", 176160768, "门控后输出投影"),
}


def layer_events(mla: bool, mode: str) -> dict[str, Event]:
    if mode not in ("fused", "materialized"):
        raise ValueError("invalid sigmoid mode")
    materialized = mode == "materialized"
    specs = MLA if mla else KDA
    rows = plan(True, materialized)["operations"] if mla else additions()
    expected = set(specs)
    if mla and not materialized:
        expected.remove("output_sigmoid")
    if not mla:
        expected.add("runtime.copy_to_core")
    amounts = {row["owner"]: (row["read_bytes"], row["write_bytes"]) for row in rows}
    if amounts.keys() != expected or len(rows) != len(expected):
        raise ValueError("missing or duplicate attention operation")
    if not mla:
        copy = amounts.pop("runtime.copy_to_core")
        if copy != (24576, 24576) or amounts[COPY] != (0, 24576):
            raise ValueError("invalid KDA copy boundary")
        amounts[COPY] = (copy[0], copy[1] + amounts[COPY][1])
    result = {}
    for name, (r, w) in amounts.items():
        _, credit, label = specs[name]
        if name == "gate_mul":
            label += "，读取物化 sigmoid 结果" if materialized else "，融合 sigmoid，读取门投影"
        result[name] = Event(
            ("MLA " if mla else "KDA ") + label, r, w, credit, 0 if name in RECURRENT else None
        )
    expected_totals = (
        ((134144, 133248) if materialized else (109568, 108672)) if mla else (88512, 186816)
    )
    if (
        sum(e.reads for e in result.values()),
        sum(e.writes for e in result.values()),
    ) != expected_totals:
        raise ValueError("invalid attention traffic")
    return result


def apply_attention(key: str, values: dict[str, Metric], event: Event) -> None:
    name = key.split(".attention.", 1)[1]
    if name not in RECURRENT:
        apply_event(values, event)
        return
    # Only the wrapper copy extends a formerly known zero read. Internal writes stay known.
    changed = {}
    for read in (True, False):
        field = "logical_read" if read else "logical_write"
        old = values[field]
        known = read == (name == COPY)
        prior = RECURRENT[name][1] if read else 0
        amount = event.reads if read else event.writes
        if (
            old.unit != "B"
            or old.formula_ref != RECURRENCE_RULE
            or old.evidence.status != "conditional"
            or old.evidence.reference
            != f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/{RUNTIME_RECURRENCE}"
            or old.status != ("known" if known else "incomplete")
            or old.value != (0 if known else None)
            or old.known_subtotal != (None if known else prior)
            or amount
            != {
                COPY: (24576, 49152),
                "recurrence.gate_bias": (24576, 0),
                "recurrence.beta_sigmoid": (192, 0),
            }[name][int(not read)]
        ):
            raise ValueError("conflicting KDA recurrence credit")
        if amount:
            changed[field] = increment(
                old, prior, amount, event.operation, "逻辑读" if read else "逻辑写"
            )
    values.update(changed)


def plan_attention(
    ir: WorkloadIR, phase: str, profile: RuntimeBaseline, config: dict[str, Any]
) -> dict[str, Event]:
    profile.validate()
    activation = profile.activation
    linear = config["linear_attn_config"]
    full = set(linear["full_attn_layers"])
    kda = set(linear["kda_layers"])
    if (
        activation is None
        or config["mla_use_nope"] is not True
        or len(full) != 24
        or len(kda) != 69
        or full | kda != set(range(1, 94))
        or (config["num_attention_heads"], config["q_lora_rank"], config["kv_lora_rank"])
        != (96, 1536, 512)
    ):
        raise ValueError("invalid attention conditions")
    plans = {mla: layer_events(mla, activation.mode) for mla in (False, True)}
    nodes = {n.id: n for n in ir.nodes}
    outputs = {t.producer: t for t in ir.tensors if t.producer}
    refs: dict[str, list[str]] = defaultdict(list)
    for member in ir.tensors:
        refs[member.storage_id].append(member.id)
    inputs: dict[str, list[str]] = defaultdict(list)
    for producer, tensor in outputs.items():
        for c in tensor.consumers:
            inputs[c].append(producer)
    counts = Counter(
        n.id.split(".attention.")[0]
        for n in ir.nodes
        if n.kind == "operator" and ".attention." in n.id
    )
    events = {}
    for i in range(93):
        layer = f"{phase}.layer.{i:03d}"
        p = layer + ".attention."
        mla = i + 1 in full
        source = layer + ".pre_attention.cast_back"
        sink = layer + ".attention_prefix." + ("reset" if i % 12 == 0 else "add")
        if (
            counts[layer] != (46 if mla else 64)
            or outputs[p + "o_proj"].consumers != [sink]
            or p + "runtime.copy_to_core" in nodes
        ):
            raise ValueError("invalid attention boundaries")
        if mla:
            projections = {"q_a_proj": 1536, "kv_a_proj": 576, "g_proj": 12288}
            edges = {
                "q_norm.square": ["q_a_proj"],
                "kv_latent": ["kv_a_proj"],
                "kv_norm.square": ["kv_latent"],
                "kv_concat": ["kv_norm.affine", "kv_shared"],
                "q_b_proj": ["q_norm.affine"],
                "q_heads": ["q_b_proj"],
                "flatten": ["v_expand"],
                "output_sigmoid": ["g_proj"],
                "gate_mul": ["flatten", "output_sigmoid"],
                "o_proj": ["gate_mul"],
            }
            shapes = {
                "q_norm.affine": [1536],
                "kv_norm.affine": [512],
                "q_b_proj": [18432],
                "output_sigmoid": [12288],
                "gate_mul": [12288],
            }
            aliases: dict[str, list[str]] = {"q_b_proj": ["q_heads"]}
        else:
            projections = {
                "q_proj": 12288,
                "k_proj": 12288,
                "v_proj": 12288,
                "g_proj": 12288,
                "f_a_proj": 128,
                "b_proj": 96,
            }
            edges = {
                "convolution.qkv_stack": ["q_proj", "k_proj", "v_proj"],
                "f_b_proj": ["f_a_proj"],
                "gate_heads": ["f_b_proj"],
                "recurrence.gate_bias": ["gate_heads"],
                "recurrence.beta_sigmoid": ["b_proj"],
                COPY: ["recurrence.readout"],
                "output_gate_heads": ["g_proj"],
                "output_norm.square": [COPY],
                "flatten": ["output_gated"],
                "o_proj": ["flatten"],
            }
            shapes = {
                "f_b_proj": [12288],
                "recurrence.gate_bias": [96, 128],
                "recurrence.beta_sigmoid": [96],
                COPY: [96, 128],
            }
            aliases = {
                "g_proj": ["output_gate_heads"],
                "f_b_proj": ["gate_heads"],
                "recurrence.beta_sigmoid": ["recurrence.beta_heads"],
                COPY: ["output_gated", "flatten"],
            }
        shapes["o_proj"] = [7168]
        for name, width in projections.items():
            if inputs[p + name] != [source]:
                raise ValueError("unexpected attention projection source")
            shapes[name] = [width]
        for name, parents in edges.items():
            if sorted(inputs[p + name]) != sorted(p + x for x in parents):
                raise ValueError("unexpected attention edge: " + name)
        for name, shape in shapes.items():
            key = p + name
            t = outputs.get(key)
            if (
                t is None
                or t.shape.value != [1, 1, *shape]
                or t.id != key + ".out"
                or t.storage_id != key + ".out.storage"
                or sorted(refs[t.storage_id])
                != sorted(p + x + ".out" for x in [name, *aliases.get(name, [])])
            ):
                raise ValueError("wrong attention shape or alias: " + name)
        for name, (op, _, _) in (MLA if mla else KDA).items():
            key = p + name
            node = nodes[key]
            if (
                node.operator != op
                or node.support != "represented"
                or node.parent_id != key.rsplit(".", 1)[0]
            ):
                raise ValueError("invalid attention owner")
            if name in plans[mla]:
                events[key] = plans[mla][name]
    if len(events) != 69 * 6 + 24 * (7 if activation.mode == "fused" else 8):
        raise ValueError("incomplete attention coverage")
    return events


def retained_credits(
    roots: tuple[str, ...], history: int, mode: str
) -> dict[str, tuple[int | None, int | None]]:
    """Guard the existing projection, KV, pv, convolution and gated-Norm charges."""
    tokens = history + 1
    mla: dict[str, tuple[int | None, int | None]] = {
        "q_absorb": (12607488, 98304),
        "q_concat": (110592, 110592),
        "kv_concat": (1152, 0),
        "cache_append": (8, 0),
        "latent_kv_write": (0, 1152),
        "cache_read": (tokens * 1152 + 4 * ((tokens + 5759) // 5760) + 4, 0),
        "qk": (110592, 0),
        "pv": (0, 98496),
        "v_expand": (12681216, 24576),
        "kv_a_proj": (8257536, None),
    }
    if mode == "fused":
        mla["output_sigmoid"] = (None, None)
    kda = {
        "convolution.qkv_stack": (73728, 0),
        "output_sigmoid": (24576, 0),
        "output_norm.square": (24576, 0),
        "output_norm.rsqrt": (0, 384),
        "output_gated": (0, 24576),
    }
    phase = roots[0].rsplit(".layer.", 1)[0]
    result = {}
    for i in range(93):
        root = f"{phase}.layer.{i:03d}.attention"
        for name, pair in (mla if root in roots else kda).items():
            result[root + "." + name] = pair
    return result


def check_retained(
    key: str, values: dict[str, Metric], pair: tuple[int | None, int | None]
) -> None:
    for field, amount in zip(("logical_read", "logical_write"), pair, strict=True):
        m = values[field]
        partial = field == "logical_read" and key.endswith((".cache_read", ".kv_a_proj"))
        status = "incomplete" if partial else "unknown" if amount is None else "known"
        if (
            m.unit != "B"
            or m.status != status
            or m.value != (None if partial else amount)
            or m.known_subtotal != (amount if partial else None)
        ):
            raise ValueError("conflicting retained attention credit: " + key)
