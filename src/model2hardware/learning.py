"""Internal, opt-in M3-D02 lessons over an already validated Artifact. No metric inference."""

import hashlib
import json
from collections import defaultdict
from typing import Any

from ._learning_content import GLOSSARY, KIMI3, OPERATORS, VERSION, Lesson
from .contracts import Artifact, NodeMetric

type Record = dict[str, Any]
MODEL = "c7945ea0e737dcaddd22c68ddb7639b1407c081c"
RUNTIME = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
CONDITIONS = {
    "kimi3.decode.vllm_0_34_0.latent_mla.fusion_fused_v20": (
        "80a81a14b7fb9ae634634fa6ea6da6f83e9da3d015eb2e5bd7bbc02452855160"
    ),
    "kimi3.decode.vllm_0_34_0.latent_mla.fusion_materialized_v20": (
        "51b9ddff7edbda9003389d8436885248d8f12a2544bd16a285cb2ab5f32dd5dc"
    ),
}


def _matches(artifact: Artifact) -> bool:
    snapshot, scenario = artifact.snapshot, artifact.scenario
    data = scenario.model_dump(mode="json", include={"formats_and_conditions"})
    encoded = json.dumps(
        data["formats_and_conditions"], sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return (
        artifact.purpose == "model_analysis"
        and snapshot is not None
        and snapshot.repository == "moonshotai/Kimi-K3"
        and snapshot.commit == MODEL
        and [(s.repository, s.commit) for s in snapshot.code_sources]
        == [("vllm-project/vllm", RUNTIME)]
        and scenario.phase == "decode"
        and scenario.batch_size == scenario.current_tokens == 1
        and scenario.output_boundary == "greedy_argmax"
        and artifact.analysis is not None
        and artifact.analysis.formula_version == "m2-resource-32-fusion"
        and CONDITIONS.get(scenario.analysis_plan) == hashlib.sha256(encoded.encode()).hexdigest()
    )


class _Mismatch(Exception):
    """An unsupported or missing anchor disables the affected chapter."""


def _lesson(name: str, anchors: list[str], **fields: str) -> Record:
    template: Lesson = OPERATORS[name] if name in OPERATORS else KIMI3[name]
    return {
        "template": name,
        "node_ids": anchors,
        "title": template.title,
        "text": template.render(fields),
        "terms": list(template.terms),
        "source": template.source,
    }


def _unavailable(reason: str) -> Record:
    return {"status": "unavailable", "reason": reason, "steps": []}


def _bound(steps: list[Record]) -> Record:
    return {"status": "bound", "steps": steps}


class _Index:
    def __init__(self, artifact: Artifact):
        self.scenario = artifact.scenario
        self.phase = artifact.scenario.id + ".decode"
        self.nodes = {n.id: n for n in artifact.ir.nodes}
        self.tensors = {t.id: t for t in artifact.ir.tensors}
        self.metrics: dict[str, list[NodeMetric]] = defaultdict(list)
        if artifact.analysis:
            for row in artifact.analysis.metrics:
                if row.node_id.endswith(".attention.q_proj"):
                    self.metrics[row.node_id].append(row)

    def check(self, key: str, kind: str = "module", op: str | None = None) -> str:
        node = self.nodes.get(key)
        if not node or node.kind != kind or node.operator != op:
            raise _Mismatch("节点缺失或类型不匹配：" + key)
        parent = None if kind == "scenario" else key.rsplit(".", 1)[0]
        if kind == "layer_group":
            parent = self.phase
        if node.parent_id != parent:
            raise _Mismatch("父级不匹配：" + key)
        if node.support != "represented":
            raise _Mismatch(f"{key} · unsupported · {node.unsupported_reason}")
        return key

    def layers(self) -> list[Record]:
        self.check(self.scenario.id, "scenario")
        self.check(self.phase, "phase")
        if sum(n.kind == "layer_group" for n in self.nodes.values()) != 93:
            raise _Mismatch("层数与快照不符")
        rows = []
        for i in range(93):
            key = self.check(f"{self.phase}.layer.{i:03}", "layer_group")
            if self.nodes[key].layer_indices != [i]:
                raise _Mismatch("层号不匹配：" + key)
            mla = (i + 1) % 4 == 0 or i == 92
            att = self.check(key + ".attention")
            ffn = self.check(key + ".ffn")
            self.check(att + (".q_a_proj" if mla else ".q_proj"), "operator", "matmul")
            self.check(
                ffn + (".gate_proj" if i == 0 else ".routed_down_proj"), "operator", "matmul"
            )
            if (
                att + (".q_proj" if mla else ".q_a_proj") in self.nodes
                or ffn + (".routed_down_proj" if i == 0 else ".gate_proj") in self.nodes
            ):
                raise _Mismatch("层类型存在冲突：" + key)
            writes = i % 12 == 0
            if ((key + ".block_write") in self.nodes) != writes:
                raise _Mismatch("跨层块边界不匹配：" + key)
            anchors = [key, att, ffn]
            if writes:
                anchors.append(self.check(key + ".block_write"))
            rows.append(
                _lesson(
                    "layer",
                    anchors,
                    number=str(i + 1),
                    index=str(i),
                    attention="MLA" if mla else "KDA",
                    ffn="MoE" if i else "Dense",
                    boundary="此处保存跨层块。" if writes else "",
                )
            )
        return rows

    def overview(self, rows: list[Record]) -> list[Record]:
        s = self.scenario
        return [
            _lesson(
                "decode",
                [self.phase, self.check(self.phase + ".metadata")],
                history=str(s.history_tokens),
                rate=str(s.target_tokens_per_second),
            ),
            _lesson("embedding", [self.check(self.phase + ".embedding")]),
            _lesson("layers", [row["node_ids"][0] for row in rows]),
            _lesson(
                "final",
                [self.check(self.phase + ".final_attnres"), self.check(self.phase + ".output")],
            ),
            _lesson(
                "head",
                [
                    self.check(self.phase + ".lm_head"),
                    self.check(self.phase + ".logits_processing"),
                ],
            ),
            _lesson("greedy", [self.check(self.phase + ".sampling")]),
        ]

    def layer(self, key: str, mla: bool, dense: bool) -> list[Record]:
        return [
            _lesson(name, [self.check(key + "." + suffix)])
            for name, suffix in (
                ("before", "pre_attention"),
                ("mla" if mla else "kda", "attention"),
                ("add_attention", "attention_prefix"),
                ("before_ffn", "pre_ffn"),
                ("dense" if dense else "moe", "ffn"),
                ("residual", "residual"),
            )
        ]

    def kda(self, att: str) -> list[Record]:
        def op(suffix: str, kind: str = "matmul") -> str:
            return self.check(att + "." + suffix, "operator", kind)

        self.check(att + ".recurrence")
        return [
            _lesson("qkv", [op(p + "_proj") for p in "qkv"]),
            _lesson(
                "conv", [self.check(att + ".convolution"), op("conv_history_write", "state_write")]
            ),
            _lesson(
                "gate",
                [
                    self.check(att + ".recurrence.q_l2"),
                    self.check(att + ".recurrence.k_l2"),
                    op("f_a_proj"),
                    op("f_b_proj"),
                    op("b_proj"),
                ],
            ),
            _lesson(
                "delta",
                [
                    op("recurrence.prediction", "state_matvec"),
                    op("recurrence.error", "subtract"),
                    op("recurrence.update", "add"),
                    op("recurrent_write", "state_write"),
                ],
            ),
            _lesson(
                "readout",
                [
                    op("recurrence.readout", "state_matvec"),
                    op("g_proj"),
                    self.check(att + ".output_norm"),
                    op("o_proj"),
                ],
            ),
        ]

    def projection(self, layer: str) -> list[Record]:
        key = layer + ".attention.q_proj"
        before = layer + ".pre_attention.cast_back"
        self.check(before, "operator", "cast")
        self.check(layer + ".attention.convolution.qkv_stack", "operator", "stack")
        refs = []
        for tid, shape, stored, role, producer, consumer in [
            (before + ".out", [1, 1, 7168], [1, 7168], "intermediate", before, key),
            (key + ".weight", [7168, 12288], [12288, 7168], "weight", None, key),
            (
                key + ".out",
                [1, 1, 12288],
                [1, 12288],
                "intermediate",
                key,
                layer + ".attention.convolution.qkv_stack",
            ),
        ]:
            t = self.tensors.get(tid)
            if (
                not t
                or t.role != role
                or t.producer != producer
                or consumer not in t.consumers
                or t.shape.value != shape
                or t.stored_shape.value != stored
                or t.storage_dtype.value != "BF16"
            ):
                raise _Mismatch("张量连接、形状或存储格式不匹配：" + tid)
            refs.append(tid)
        metrics = self.metrics[key]
        if sorted(m.name for m in metrics) != sorted(
            ["macs", "flops", "resident_capacity", "logical_read", "logical_write"]
        ):
            raise _Mismatch("投影指标缺失或不唯一：" + key)
        weight = self.tensors[refs[1]].shape.value
        assert weight is not None
        q = _lesson("q", [key])
        q["tensor_ids"] = refs
        # Resolve by ID/name against the existing report; never copy a subtotal into a value.
        q["metric_names"] = [row.name for row in metrics]
        return [q, _lesson("matmul", [key], width=str(weight[0]), columns=str(weight[1]))]


def build_lessons(artifact: Artifact) -> Record:
    """Return a separate navigation index. Absence never suppresses an engineering record."""
    if not _matches(artifact):
        return {"version": VERSION, **_unavailable("模型、运行时、分析计划或条件未适配")}
    index = _Index(artifact)
    try:
        rows = index.layers()
    except _Mismatch as exc:
        return {"version": VERSION, **_unavailable(str(exc))}
    chapters: dict[str, Record] = {"layers": _bound(rows)}
    try:
        chapters["decode"] = _bound(index.overview(rows))
    except _Mismatch as exc:
        chapters["decode"] = _unavailable(str(exc))
    for row in rows:
        layer, att, ffn = row["node_ids"][:3]
        mla = att + ".q_a_proj" in index.nodes
        try:
            chapters[layer] = _bound(index.layer(layer, mla, ffn + ".gate_proj" in index.nodes))
            if mla:
                continue
            chapters[att] = _bound(index.kda(att))
            chapters[att + ".q_proj"] = _bound(index.projection(layer))
        except _Mismatch as exc:
            for target in [layer] if mla else [layer, att, att + ".q_proj"]:
                chapters.setdefault(target, _unavailable(str(exc)))
    return {
        "version": VERSION,
        "status": "available",
        "plan": artifact.scenario.analysis_plan,
        "route": [
            "decode",
            "layers",
            index.phase + ".layer.001",
            index.phase + ".layer.001.attention",
            index.phase + ".layer.001.attention.q_proj",
        ],
        "semantic_coverage": artifact.semantic_coverage,
        "completeness": artifact.analysis.completeness if artifact.analysis else None,
        "glossary": dict(GLOSSARY),
        "chapters": chapters,
    }
