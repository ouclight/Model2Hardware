"""F07-A: logical liveness and access coverage. No product charges or GPU execution."""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from model2hardware.addressing_consumer import FORMULA_VERSION
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.contracts import Artifact, Metric
from model2hardware.linear_path_sources import mla_memory_sources, mla_sources
from model2hardware.mla_memory import triton_case
from model2hardware.runtime_profile import HYBRID_PROFILE
from model2hardware.scenarios import make_kimi3_decode_scenario
from model2hardware.snapshots import load_kimi3_runtime_baseline_evidence, load_kimi3_sources
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

Row = dict[str, Any]
# Only the four reviewed I04 reference exports. Never interpret arbitrary metrics as evidence.
REFERENCES: dict[tuple[int, float], str] = {
    (0, 20): "f9ebca9e47e4470f66547d857f83cd2b712b220efd97db1950cf84771c9f7bf5",
    (4096, 20): "feba54b92dc35a9bbd695f42eeafe6ea03fd65ea86b2bd0bdd3036fc165d9010",
    (4096, 40): "716dcf628d76c2cd4aad5d2cc3842805c8b5e3e22b758eb3daa71817d87ed4fd",
    (8192, 20): "68dbcdfd365f5db9f548e4966d9898aca53bddff45e846b8ac06a96cb5217e8a",
}


def peak(intervals: list[tuple[str, int, int]], sizes: Mapping[str, int | None]) -> Row:
    """Half-open event ranges. An ID costs once while any alias is live."""
    events: dict[int, Counter[str]] = defaultdict(Counter)
    for sid, start, end in intervals:
        if not sid or type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("invalid lifetime")
        events[start][sid] += 1
        events[end][sid] -= 1
    if not intervals or {i[0] for i in intervals} != sizes.keys():
        raise ValueError("missing or unrelated storage")
    if any(v is not None and (type(v) is not int or v < 0) for v in sizes.values()):
        raise ValueError("invalid storage size")
    live: Counter[str] = Counter()
    count = used = max_count = max_used = first = 0
    for step, changes in sorted(events.items()):
        for sid, change in changes.items():
            previous = live[sid]
            live[sid] += change
            transition = int(live[sid] > 0) - int(previous > 0)
            count += transition
            used += transition * (sizes[sid] or 0)
        if count > max_count:
            first, max_count = step, count
        max_used = max(max_used, used)
    return dict(
        max_live_ids=max_count,
        first_step=first,
        peak_bytes=None if None in sizes.values() else max_used,
    )


def workspace_example(tokens: int) -> Row:
    """M=N and enough SMs for the cap not to bind. Only the specified three buffers."""
    if type(tokens) is not int or tokens < 1:
        raise ValueError("expected positive visible tokens")
    splits = 1 << (max(1, tokens // 512) - 1).bit_length()
    minimum_sms = max(1, splits // 2)
    case = triton_case(tokens, tokens, minimum_sms, 96, 512)
    sizes = {"output": 98304, "lse": 192, "logits": case["logits_B"]}
    # zeros(output), zeros(lse), logits request, stage 1, stage 2, return.
    lifetime = [("output", 0, 6), ("lse", 1, 6), ("logits", 2, 5)]
    return dict(
        selected=False,
        metadata_max_seq_len=tokens,
        minimum_sms=minimum_sms,
        call=case,
        intervals=lifetime,
        three_buffers=peak(lifetime, sizes),
        zeros_payload_bytes=sizes["output"] + sizes["lse"],
        pv_write_already_counted_bytes=case["output_write_B"] + case["lse_write_B"],
        actual_workspace_reservation_bytes=None,
    )


def inventory(data: Artifact) -> tuple[list[Row], Row]:
    assert data.analysis is not None
    ir = data.ir
    operators = [node for node in ir.nodes if node.kind == "operator"]
    order = {op.id: i for i, op in enumerate(operators)}
    outputs = {t.producer: t for t in ir.tensors if t.producer is not None}
    if (
        len(order) != 16195
        or outputs.keys() != order.keys()
        or sum(t.producer is not None for t in ir.tensors) != len(order)
    ):
        raise ValueError("expected one output per K3 operator")
    stores = {s.id: s for s in ir.storages}
    activation = {sid for sid, store in stores.items() if store.category == "activation"}
    if len(activation) != 15175 or any(
        stores[sid].capacity.status != "unknown" for sid in activation
    ):
        raise ValueError("unexpected activation coverage")
    refs = Counter(t.storage_id for t in ir.tensors)
    metrics: dict[tuple[str, str], Metric] = {
        (r.node_id, r.name): r.metric for r in data.analysis.metrics
    }
    phase = data.scenario.id + ".decode"
    mla = {*range(3, 92, 4), 92}
    rows = []
    intervals = []
    modules: dict[str, Counter[str]] = defaultdict(Counter)
    for op in operators:
        step = order[op.id]
        t = outputs[op.id]
        sid = t.storage_id
        users = [order[u] for u in t.consumers]
        if any(u <= step for u in users) or (
            not users and t.role not in {"output", "state_output"}
        ):
            raise ValueError("invalid operator order or missing consumer")
        parts = op.id.removeprefix(phase + ".").split(".")
        family = parts[0]
        if family == "layer":
            layer = int(parts[1])
            family = parts[2]
            if family == "attention":
                family = "MLA" if layer in mla else "KDA"
            elif family == "ffn":
                family = "MoE" if layer else "dense"
        group = modules[family]
        group["operators"] += 1
        group[op.support] += 1
        end = None
        if sid in activation:
            end = max(users) + 1 if users else len(order)
            intervals.append((sid, step, end))
            group["activations"] += 1
            if t.storage_dtype.value is None:
                group["unknown_dtype"] += 1
        row = dict(
            step=step,
            node_id=op.id,
            module=family,
            operator=op.operator,
            support=op.support,
            tensor_id=t.id,
            storage_id=sid,
            category=stores[sid].category,
            references=refs[sid],
            storage_dtype=t.storage_dtype.value,
            consumers=len(users),
            end_exclusive=end,
        )
        for direction in ("read", "write"):
            m = metrics[op.id, "logical_" + direction]
            if m.unit != "B":
                raise ValueError("unexpected access unit")
            group[direction + "_" + m.status] += 1
            row[direction + "_status"] = m.status
            row[direction + "_bytes"] = m.value
            row[direction + "_subtotal"] = m.known_subtotal
        rows.append(row)
    if len(intervals) != 15985 or any(
        t.stored_shape.value is not None for t in ir.tensors if t.storage_id in activation
    ):
        raise ValueError("unexpected activation storage shapes")
    for i in mla:
        pv = metrics[f"{phase}.layer.{i:03d}.attention.pv", "logical_write"]
        if pv.status != "known" or pv.value != 98496:
            raise ValueError("MLA output write credit changed")
    summary = dict(
        operators=len(rows),
        activation_tensors=len(intervals),
        activation_storages=len(activation),
        alias_multiplicity={
            str(n): count for n, count in Counter(refs[s] for s in activation).items()
        },
        workspace_records=sum(s.category == "workspace" for s in ir.storages),
        logical_order=peak(intervals, dict.fromkeys(activation)),
        modules=dict(modules),
        total_temporary_peak_bytes=None,
        total_activation_read_bytes=None,
        total_activation_write_bytes=None,
    )
    return rows, summary


def load_reference(path: Path, root: Path) -> tuple[Artifact, str, Row]:
    with path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) > MAX_INPUT_BYTES or digest not in REFERENCES.values():
        raise ValueError("expected an unchanged F06-I04 reference export")
    data = Artifact.model_validate_json(raw)
    scenario = data.scenario
    history, rate = scenario.history_tokens, scenario.target_tokens_per_second
    fixed = load_kimi3_sources(root)
    fixed.snapshot.code_sources[0].files.extend(load_kimi3_runtime_baseline_evidence(root))
    if (
        REFERENCES.get((history, rate)) != digest
        or data.snapshot != fixed.snapshot
        or data.analysis is None
        or data.analysis.formula_version != FORMULA_VERSION
        or scenario
        != make_kimi3_decode_scenario(
            sources_root=root,
            target_tokens_per_second=rate,
            history_tokens=history,
            runtime_profile_path=HYBRID_PROFILE,
        )
    ):
        raise ValueError("unexpected F06 reference identity")
    return data, digest, fixed.text_config


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, digest, _ = load_reference(path, root)
    scenario = data.scenario
    history, rate = scenario.history_tokens, scenario.target_tokens_per_second
    rows, summary = inventory(data)
    return dict(
        scope="F07-A",
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        artifact_sha256=digest,
        history_tokens=history,
        target_tokens_per_second=rate,
        profile_sha256=scenario.formats_and_conditions["runtime_profile_sha256"].value,
        sources=[mla_sources(root), mla_memory_sources(root)],
        operators=rows,
        summary=summary,
        workspace_example=workspace_example(history + 1),
        assumptions=[
            "仅按 IR 叶登记顺序观察逻辑引用，未确定执行调度、物化或真实释放时点。",
            "读写状态属于整个算子，可能含权重或状态。零访问不能推出零复制。未推算 HBM 流量。",
            "Triton MLA 单行条件样例，非 batch-invariant，无滑窗，M=N，SM 上限不截断。"
            "仅列单次三缓冲区，不跨层累加。",
        ],
    )
