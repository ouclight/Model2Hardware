"""Incremental KIMI 3 Decode adapter. Opaque regions are explicitly unsupported."""

import math
from pathlib import Path
from typing import Any

from model2hardware.addressing_consumer import FORMULA_VERSION as CONSUMER_FORMULA_VERSION
from model2hardware.attention_boundaries import FORMULA_VERSION as ACTIVATION_FORMULA_VERSION
from model2hardware.base_weights import BaseWeights
from model2hardware.contracts import (
    Artifact,
    Evidence,
    GraphNode,
    KnownText,
    Metric,
    Scenario,
    Shape,
    Storage,
    Tensor,
    WorkloadIR,
)
from model2hardware.conv_access import FORMULA_VERSION as CONV_FORMULA_VERSION
from model2hardware.conv_conditions import verify_case_sources
from model2hardware.devices import empty_catalog, recommend
from model2hardware.gated_norm_access import verify_gated_norm
from model2hardware.kda_access import kda_access_regions
from model2hardware.kimi3_ops import (
    Ops,
    attnres,
    check_expansion_config,
    dense,
    kda,
    mla,
    moe,
    norm,
)
from model2hardware.mla_cache import MLACachePlan
from model2hardware.mla_conditions import verify_mla_layers
from model2hardware.mla_projection import FORMULA_VERSION as MLA_FORMULA_VERSION
from model2hardware.mla_projection import apply_mla_projections
from model2hardware.output_access import FORMULA_VERSION as OUTPUT_FORMULA_VERSION
from model2hardware.output_access import apply_output
from model2hardware.resource_analysis import resource_analysis
from model2hardware.resource_rules import OperatorSpec
from model2hardware.routing_access import apply_routing
from model2hardware.runtime_layout import plan_kimi3_runtime
from model2hardware.runtime_profile import (
    ACTIVATION_SPEC,
    ADDRESS_SPEC,
    CONV_SCOPE,
    CONV_SPEC,
    COUNTS_SPEC,
    EXPERT_DOWN_SPEC,
    EXPERT_WORKSPACE_SPEC,
    FFN_SPEC,
    FUSION_SPEC,
    HYBRID_SPEC,
    INTEGRATION_SPEC,
    KDA_INTEGRATION_SCOPE,
    KDA_PROJECTION_SPEC,
    KDA_RECURRENCE_SPEC,
    MERGE_SPEC,
    MLA_ATTENTION_SPEC,
    MLA_BMM_SPEC,
    MLA_LINEAR_SPEC,
    MLA_SPEC,
    PROJECTION_SPEC,
    SEMANTICS_SPEC,
    WEIGHTS_SPEC,
    AddressProfile,
    CountsProfile,
    ExpertDownProfile,
    ExpertWorkspaceProfile,
    FFNProfile,
    FusionProfile,
    KDAProjectionProfile,
    KDARecurrenceProfile,
    MergeProfile,
    MLAAttentionProfile,
    MLABMMProfile,
    MLALinearProfile,
    ProjectionProfile,
    RuntimeBaseline,
    load_runtime_baseline,
)
from model2hardware.runtime_state import FORMULA_VERSION as KDA_FORMULA_VERSION
from model2hardware.runtime_state import apply_kda_state_capacity
from model2hardware.scenarios import _make_kimi3_decode_scenario
from model2hardware.selection_counts import FORMULA_VERSION as COUNTS_FORMULA_VERSION
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_MODEL,
    Kimi3Sources,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)
from model2hardware.weight_binding import bind_checkpoint
from model2hardware.weight_reads import FORMULA_VERSION as READ_FORMULA_VERSION

FORMAT_REASON = "该 Tensor 的运行格式尚未核验；不能由全局 dtype 推定。"
STORAGE_REASON = "物理布局、量化/物化及存储精度尚未接入，容量未知。"


def _positive(config: dict[str, Any], name: str) -> int:
    value = config.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"invalid positive model parameter: {name}")
    return value


def _layer_kinds(config: dict[str, Any]) -> list[tuple[str, str]]:
    count = _positive(config, "num_hidden_layers")
    linear = config["linear_attn_config"]
    full, kda = linear["full_attn_layers"], linear["kda_layers"]
    if any(type(i) is not int for i in [*full, *kda]):
        raise ValueError("layer indices must be integers")
    if sorted([*full, *kda]) != list(range(1, count + 1)):
        raise ValueError("KDA/MLA layers must partition the layer list exactly")
    dense = config["first_k_dense_replace"]
    frequency = _positive(config, "moe_layer_freq")
    if type(dense) is not int or not 0 <= dense <= count:
        raise ValueError("invalid dense layer count")
    if config.get("mla_use_nope") is not True or config.get("tie_word_embeddings") is not False:
        raise ValueError("unsupported position/weight-sharing variant")
    if config.get("hidden_act") != "situ" or config.get("num_nextn_predict_layers") != 0:
        raise ValueError("unsupported activation or speculative branch")
    return [
        ("MLA" if i + 1 in full else "KDA", "MoE" if i >= dense and i % frequency == 0 else "dense")
        for i in range(count)
    ]


class _Graph:
    def __init__(self, sources: Kimi3Sources):
        self.sources = sources
        self.nodes: list[GraphNode] = []
        self.tensors: dict[str, Tensor] = {}
        self.storages: dict[str, Storage] = {}
        self.matmul_dimensions: dict[str, tuple[int, int, int]] = {}
        self.operation_specs: dict[str, OperatorSpec] = {}
        self.runtime_urls = {item.path: item.url for item in sources.snapshot.code_sources[0].files}
        self.runtime_urls.update({item.path: item.url for item in sources.snapshot.files})

    def evidence(self, explanation: str, source: str = RUNTIME_MODEL) -> Evidence:
        return Evidence(
            status="conditional",
            reference=self.runtime_urls[source],
            explanation=explanation,
            assumptions=["固定快照、单 token、未分片逻辑数据流；非 kernel trace 或实际物理布局。"],
        )

    def node(
        self,
        node_id: str,
        parent: str | None,
        label: str,
        kind: str,
        *,
        operator: str | None = None,
        reason: str | None = None,
        layers: list[int] | None = None,
        source: str = RUNTIME_MODEL,
    ) -> str:
        self.nodes.append(
            GraphNode.model_validate(
                {
                    "id": node_id,
                    "parent_id": parent,
                    "label": label,
                    "kind": kind,
                    "operator": operator,
                    "support": "unsupported" if reason else "represented",
                    "unsupported_reason": reason,
                    "layer_indices": layers or [],
                    "evidence": [self.evidence(reason or label, source).model_dump()],
                }
            )
        )
        return node_id

    def tensor(
        self,
        tensor_id: str,
        shape: list[int] | None,
        producer: str | None,
        *,
        role: str = "intermediate",
        category: str = "activation",
        storage_id: str | None = None,
        source: str = RUNTIME_MODEL,
    ) -> str:
        if tensor_id in self.tensors:
            raise ValueError("duplicate generated tensor")
        storage_id = storage_id or tensor_id + ".storage"
        evidence = self.evidence("逻辑维度来自配置/调用边界；物理格式仍待核验。", source)
        if storage_id not in self.storages:
            self.storages[storage_id] = Storage.model_validate(
                {
                    "id": storage_id,
                    "category": category,
                    "capacity": Metric(
                        value=None,
                        unit="B",
                        status="unknown",
                        reason=STORAGE_REASON,
                        known_subtotal=None,
                        formula_ref=None,
                        evidence=evidence,
                    ).model_dump(),
                }
            )
        unknown = KnownText(value=None, reason=FORMAT_REASON).model_dump()
        self.tensors[tensor_id] = Tensor.model_validate(
            {
                "id": tensor_id,
                "shape": Shape(
                    value=shape, reason=None if shape is not None else "区域内部元数据尚未展开。"
                ).model_dump(),
                "stored_shape": Shape(value=None, reason=STORAGE_REASON).model_dump(),
                "storage_dtype": unknown,
                "compute_dtype": unknown,
                "accumulation_dtype": unknown,
                "storage_id": storage_id,
                "role": role,
                "producer": producer,
                "consumers": [],
                "evidence": [evidence.model_dump()],
            }
        )
        return tensor_id

    def op(
        self,
        parent: str,
        name: str,
        label: str,
        operator: str,
        inputs: list[str],
        output_shape: list[int] | None,
        *,
        reason: str | None = None,
        source: str = RUNTIME_MODEL,
        contraction: str | None = None,
        reduction_axes: tuple[int, ...] | None = None,
        integer: bool = False,
        parameter_independent: bool = False,
    ) -> str:
        op_id = self.node(
            parent + "." + name,
            parent,
            label,
            "operator",
            operator=operator,
            reason=reason,
            source=source,
        )
        for input_id in dict.fromkeys(inputs):
            self.tensors[input_id].consumers.append(op_id)
        output = self.tensor(op_id + ".out", output_shape, op_id, source=source)
        self.operation_specs[op_id] = OperatorSpec(
            tuple(inputs), output, contraction, reduction_axes, integer, parameter_independent
        )
        return output

    def module(self, parent: str, name: str, label: str) -> str:
        return self.node(parent + "." + name, parent, label, "module")

    def opaque(
        self,
        parent: str,
        name: str,
        label: str,
        inputs: list[str],
        shape: list[int] | None,
        reason: str,
        source: str = RUNTIME_MODEL,
    ) -> str:
        module = self.module(parent, name, label)
        return self.op(
            module,
            "unexpanded",
            label + "（尚未展开）",
            "unexpanded." + name,
            inputs,
            shape,
            reason=reason,
            source=source,
        )

    def matmul(
        self,
        module: str,
        name: str,
        input_id: str,
        k: int,
        n: int,
        *,
        source: str = RUNTIME_MODEL,
    ) -> str:
        shape = self.tensors[input_id].shape.value
        if shape is None or shape[-1] != k:
            raise ValueError("projection input shape mismatch")
        weight = self.tensor(
            module + "." + name + ".weight",
            [k, n],
            None,
            role="weight",
            category="weight",
            source=source,
        )
        output = self.op(
            module,
            name,
            f"{name}: [...,{k}] × [{k},{n}]",
            "matmul",
            [input_id, weight],
            [*shape[:-1], n],
            source=source,
            contraction="".join("abcd"[: len(shape) - 1])
            + "k,kn->"
            + "".join("abcd"[: len(shape) - 1])
            + "n",
        )
        self.matmul_dimensions[output.removesuffix(".out")] = (math.prod(shape[:-1]), k, n)
        return output

    def state(
        self, attention: str, name: str, before: list[int], after: list[int], source: str
    ) -> None:
        op_id = attention.removesuffix(".out")
        storage = op_id + "." + name + ".storage"
        state_input = self.tensor(
            op_id + "." + name + ".before",
            before,
            None,
            role="state_input",
            category="persistent_state",
            storage_id=storage,
            source=source,
        )
        self.tensors[state_input].consumers.append(op_id)
        self.tensor(
            op_id + "." + name + ".after",
            after,
            op_id,
            role="state_output",
            category="persistent_state",
            storage_id=storage,
            source=source,
        )


def _check_scenario(
    scenario: Scenario, sources_root: Path, *, runtime_profile: RuntimeBaseline | None = None
) -> Scenario:
    scenario = Scenario.model_validate(scenario.model_dump())
    baseline = _make_kimi3_decode_scenario(
        sources_root=sources_root,
        target_tokens_per_second=scenario.target_tokens_per_second,
        history_tokens=scenario.history_tokens,
        runtime_profile=runtime_profile,
    )
    for field in (
        "phase",
        "batch_size",
        "current_tokens",
        "max_sequence_tokens",
        "output_boundary",
        "analysis_plan",
        "token_rate_scope",
    ):
        if getattr(scenario, field) != getattr(baseline, field):
            raise ValueError("scenario differs from the supported KIMI baseline")
    supplied = {name: item.value for name, item in scenario.formats_and_conditions.items()}
    expected = {name: item.value for name, item in baseline.formats_and_conditions.items()}
    if supplied != expected:
        raise ValueError("format overrides are not supported by this partial adapter")
    if runtime_profile is not None:
        # Values drive configuration, not prose. Rebuild applicable reasons/evidence
        # from verified inputs instead of interpreting or trusting arbitrary prose.
        scenario.formats_and_conditions = baseline.formats_and_conditions
        scenario.evidence = baseline.evidence
    return scenario


def build_kimi3_decode(
    scenario: Scenario,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    runtime_profile_path: Path | None = None,
) -> Artifact:
    profile = (
        load_runtime_baseline(runtime_profile_path) if runtime_profile_path is not None else None
    )
    return _build_kimi3_decode(
        scenario, sources_root=sources_root, manifest_path=manifest_path, runtime_profile=profile
    )


def _build_kimi3_decode(
    scenario: Scenario,
    *,
    sources_root: Path,
    manifest_path: Path,
    runtime_profile: RuntimeBaseline | None,
) -> Artifact:
    """Internal builder consuming one verified profile, never rereading its path."""
    scenario = _check_scenario(scenario, sources_root, runtime_profile=runtime_profile)
    is_conv = runtime_profile is not None and runtime_profile.is_conv
    is_semantics = runtime_profile is not None and runtime_profile.is_semantics
    is_mla = runtime_profile is not None and runtime_profile.is_mla
    if is_conv:
        verify_case_sources(sources_root, manifest_path)
    sources = load_kimi3_sources(sources_root, manifest_path)
    if runtime_profile is not None:
        sources.snapshot.code_sources[0].files.extend(
            load_kimi3_runtime_baseline_evidence(sources_root, manifest_path)
        )
    config = sources.text_config
    kinds = _layer_kinds(config)
    check_expansion_config(config)
    hidden = _positive(config, "hidden_size")
    vocab = _positive(config, "vocab_size")
    intermediate = _positive(config, "intermediate_size")
    block_size = _positive(config, "attn_res_block_size")
    linear = config["linear_attn_config"]
    for name in ("num_heads", "head_dim", "short_conv_kernel_size"):
        _positive(linear, name)
    _positive(config, "kv_lora_rank")
    _positive(config, "qk_rope_head_dim")
    hidden_shape = [1, 1, hidden]
    graph = _Graph(sources)
    root = graph.node(scenario.id, None, "KIMI 3 Decode 部分分析", "scenario")
    if runtime_profile is not None:
        graph.nodes[0].evidence.append(
            Evidence(
                status="conditional",
                reference=CONV_SPEC if is_conv else INTEGRATION_SPEC + "#实施顺序与后续关口",
                explanation=CONV_SCOPE if is_conv else KDA_INTEGRATION_SCOPE,
                assumptions=[f"profile SHA-256={runtime_profile.sha256}；只选择静态分析条件。"],
            )
        )
    if is_mla:
        # Each overlay adds its own evidence. Keep inherited conditions on the root.
        graph.nodes[0].evidence.extend(
            item.model_copy(deep=True)
            for item in scenario.evidence
            if item.reference
            in (
                MLA_SPEC,
                SEMANTICS_SPEC,
                WEIGHTS_SPEC,
                HYBRID_SPEC,
                ACTIVATION_SPEC,
                COUNTS_SPEC,
                ADDRESS_SPEC,
                MERGE_SPEC,
                PROJECTION_SPEC,
                FFN_SPEC,
                EXPERT_WORKSPACE_SPEC,
                MLA_LINEAR_SPEC,
                MLA_BMM_SPEC,
                MLA_ATTENTION_SPEC,
                FUSION_SPEC,
                EXPERT_DOWN_SPEC,
                KDA_RECURRENCE_SPEC,
                KDA_PROJECTION_SPEC,
            )
        )
    phase = graph.node(root + ".decode", root, "Decode 单步", "phase")
    token = graph.tensor(root + ".token_id", [1, 1], None, role="input", category="input_output")
    meta = Ops(graph, graph.module(phase, "metadata", "Decode 元数据"), RUNTIME_MODEL)
    length = meta.op(
        "history",
        "scenario_constant",
        [],
        [1],
        f"场景历史长度 S={scenario.history_tokens}，不含当前 token",
    )
    position = meta.unary("position", "identity", length, "当前逻辑位置 = S")
    valid = meta.op("length", "add_scalar", [length], [1], "本步有效长度 = S + 1", integer=True)
    metadata = meta.op(
        "addressing",
        "unexpanded.cache_addressing",
        [position, valid],
        [1],
        "物理分页、slot mapping 和 KDA 状态索引待运行条件核验",
        reason="逻辑位置与有效长度已展开；分页、slot mapping/状态寻址仍未指定，不补造物理地址。",
    )
    embed = graph.module(phase, "embedding", "Embedding")
    weight = graph.tensor(
        embed + ".weight", [vocab, hidden], None, role="weight", category="weight"
    )
    prefix = graph.op(
        embed, "lookup", "Embedding lookup", "embedding_lookup", [token, weight], hidden_shape
    )
    blocks: list[str] = []
    for index, (attention_kind, ffn_kind) in enumerate(kinds):
        layer = graph.node(
            phase + f".layer.{index:03d}",
            phase,
            f"Layer {index} · {attention_kind} + {ffn_kind}",
            "layer_group",
            layers=[index],
        )
        pre = attnres(graph, layer, "pre_attention", prefix, blocks, config)
        writes_block = index % block_size == 0
        if writes_block:
            # Save the pre-attention PREFIX, not the normalized attention input.
            writer = graph.module(layer, "block_write", "保存当前跨层块")
            blocks.append(
                graph.op(writer, "copy", "写入原始 prefix", "block_write", [prefix], hidden_shape)
            )
        if attention_kind == "KDA":
            attention = kda(graph, layer, pre, metadata, config, triton_norm=is_semantics)
        else:
            attention = mla(
                graph, layer, pre, metadata, scenario.history_tokens, config, triton_mla=is_mla
            )
        update = Ops(
            graph,
            graph.module(layer, "attention_prefix", "Attention 后 prefix 更新"),
            RUNTIME_MODEL,
        )
        post_prefix = (
            update.unary("reset", "identity", attention, "块边界：以 attention 结果重置 prefix")
            if writes_block
            else update.op("add", "add", [prefix, attention], hidden_shape, "prefix + attention")
        )
        post = attnres(graph, layer, "pre_ffn", post_prefix, blocks, config)
        if ffn_kind == "dense":
            ffn = dense(
                Ops(graph, graph.module(layer, "ffn", "Dense MLP"), RUNTIME_MODEL),
                post,
                intermediate,
                config,
            )
        else:
            ffn = moe(graph, layer, post, config, fused_router=is_semantics)
        residual = graph.module(layer, "residual", "FFN 后 prefix 更新")
        prefix = graph.op(
            residual, "add", "Prefix + FFN", "elementwise_add", [post_prefix, ffn], hidden_shape
        )
    final = attnres(graph, phase, "final_attnres", prefix, blocks, config, output_norm=False)
    output = Ops(graph, graph.module(phase, "output", "输出归一化"), RUNTIME_MODEL)
    normalized = norm(output, "final_norm", final, config["rms_norm_eps"])
    head = graph.module(phase, "lm_head", "LM head")
    raw_logits = graph.matmul(head, "projection", normalized, hidden, vocab)
    logits = graph.opaque(
        phase,
        "logits_processing",
        "Logits 输出处理",
        [raw_logits],
        [1, 1, vocab],
        "具体输出转换/后处理与运行条件尚未展开，不能继承示例的 FP32 标注。",
    )
    graph.tensors[logits].role = "output"
    sampling = graph.module(phase, "sampling", "Greedy 生成边界")
    next_token = graph.op(
        sampling, "argmax", "Argmax", "argmax", [logits], [1, 1], reduction_axes=(-1,)
    )
    graph.tensors[next_token].role = "output"
    ir = WorkloadIR(
        nodes=graph.nodes,
        tensors=list(graph.tensors.values()),
        storages=list(graph.storages.values()),
        dependencies=[],
    )
    if sources.checkpoint is None:
        raise ValueError("model analysis requires verified checkpoint metadata")
    mla_cache = None
    if runtime_profile is not None and runtime_profile.is_mla:
        layers = verify_mla_layers(ir, scenario, config, kinds, sources.checkpoint)
        mla_cache = MLACachePlan(
            tuple(row["node_id"] for row in layers), scenario.history_tokens, runtime_profile
        )
    bind_checkpoint(ir, config, sources.checkpoint, graph.runtime_urls)
    runtime_plan = plan_kimi3_runtime(
        ir,
        config,
        graph.runtime_urls,
        configuration_selected=runtime_profile is not None,
        conv_configuration=is_conv,
        mla_configuration=is_mla,
    )
    scope_notes = (
        apply_kda_state_capacity(
            ir,
            config,
            runtime_profile,
            sources.snapshot.code_sources[0].files,
            runtime_plan.resident_extras,
        )
        if runtime_profile is not None
        else None
    )
    if mla_cache is not None:
        assert scope_notes is not None
        scope_notes.update(
            apply_mla_projections(
                ir, config, sources.checkpoint, graph.operation_specs, mla_cache, runtime_plan
            )
        )
    if runtime_profile is not None and runtime_profile.is_semantics:
        apply_routing(
            ir,
            phase,
            config,
            sources.checkpoint,
            runtime_profile,
            graph.operation_specs,
            runtime_plan.access_plans,
        )
        apply_output(
            ir,
            phase,
            config,
            sources.checkpoint,
            runtime_profile,
            graph.operation_specs,
            runtime_plan.access_plans,
        )
    analysis = resource_analysis(
        ir,
        graph.operation_specs,
        runtime_plan.access_plans,
        resident_extras=runtime_plan.resident_extras,
        resident_scope_notes=scope_notes,
        mla_cache=mla_cache,
        base_weights=(
            BaseWeights(phase, runtime_profile, config, sources.checkpoint)
            if runtime_profile is not None and runtime_profile.is_weights
            else None
        ),
        gated_norm=(
            verify_gated_norm(
                sources_root,
                phase,
                [i for i, (kind, _) in enumerate(kinds) if kind == "KDA"],
                sources.checkpoint,
                runtime_profile,
            )
            if runtime_profile is not None and runtime_profile.is_semantics
            else None
        ),
        access_regions=(
            kda_access_regions(
                ir,
                config,
                sources.checkpoint,
                runtime_profile,
                sources.snapshot.code_sources[0].files,
            )
            if runtime_profile is not None
            else ()
        ),
    )
    if runtime_profile is not None and isinstance(runtime_profile.activation, MergeProfile):
        from model2hardware.merge_storage import apply_merge_storage

        merge = next(e for e in scenario.evidence if e.reference == MERGE_SPEC)
        if isinstance(runtime_profile.activation, ProjectionProfile):
            from model2hardware.projection_storage import verify_parameters

            verify_parameters(config, sources.checkpoint)
            projection = next(e for e in scenario.evidence if e.reference == PROJECTION_SPEC)
            apply_merge_storage(ir, analysis, phase, merge, projection=projection)
            analysis.formula_version = "m2-resource-23-moe-projection-storage"
            if isinstance(runtime_profile.activation, FFNProfile):
                from model2hardware.ffn_storage import apply_ffn_storage, verify_ffn_parameters

                verify_ffn_parameters(config, sources.checkpoint)
                ffn_proof = next(e for e in scenario.evidence if e.reference == FFN_SPEC)
                apply_ffn_storage(ir, analysis, phase, ffn_proof)
                analysis.formula_version = "m2-resource-24-ffn-storage"
                if isinstance(runtime_profile.activation, KDAProjectionProfile):
                    from model2hardware.kda_projection_storage import apply_kda_projections

                    apply_kda_projections(
                        ir,
                        analysis,
                        phase,
                        next(e for e in scenario.evidence if e.reference == KDA_PROJECTION_SPEC),
                        config,
                        sources.checkpoint,
                    )
                    analysis.formula_version = "m2-resource-25-kda-projection-storage"
                if isinstance(runtime_profile.activation, ExpertWorkspaceProfile):
                    from model2hardware.expert_workspace import apply_expert_workspace

                    apply_expert_workspace(
                        ir,
                        analysis,
                        phase,
                        next(e for e in scenario.evidence if e.reference == EXPERT_WORKSPACE_SPEC),
                    )
                    analysis.formula_version = "m2-resource-26-expert-workspace"
                if isinstance(runtime_profile.activation, MLALinearProfile):
                    from model2hardware.mla_linear_storage import apply_mla_linear

                    proof = next(e for e in scenario.evidence if e.reference == MLA_LINEAR_SPEC)
                    apply_mla_linear(
                        ir,
                        analysis,
                        phase,
                        proof,
                        config,
                        sources.checkpoint,
                        runtime_profile.activation.mode,
                    )
                    analysis.formula_version = "m2-resource-27-mla-linear"
                if isinstance(runtime_profile.activation, MLABMMProfile):
                    from model2hardware.mla_bmm_storage import apply_mla_bmm

                    proof = next(e for e in scenario.evidence if e.reference == MLA_BMM_SPEC)
                    apply_mla_bmm(ir, analysis, phase, proof, sources.checkpoint)
                    analysis.formula_version = "m2-resource-28-mla-bmm"
                if isinstance(runtime_profile.activation, MLAAttentionProfile):
                    from model2hardware.mla_attention_storage import apply_mla_attention

                    proof = next(e for e in scenario.evidence if e.reference == MLA_ATTENTION_SPEC)
                    apply_mla_attention(ir, analysis, phase, proof, scenario.history_tokens)
                    analysis.formula_version = "m2-resource-29-mla-attention"
                if isinstance(runtime_profile.activation, KDARecurrenceProfile):
                    from model2hardware.kda_recurrence_storage import apply_kda_recurrence

                    proof = next(e for e in scenario.evidence if e.reference == KDA_RECURRENCE_SPEC)
                    apply_kda_recurrence(ir, analysis, phase, proof, config)
                    analysis.formula_version = "m2-resource-30-kda-recurrence"
                if isinstance(runtime_profile.activation, ExpertDownProfile):
                    from model2hardware.expert_down_storage import apply_expert_down

                    proof = next(e for e in scenario.evidence if e.reference == EXPERT_DOWN_SPEC)
                    apply_expert_down(ir, analysis, phase, proof)
                    analysis.formula_version = "m2-resource-31-expert-down"
                if isinstance(runtime_profile.activation, FusionProfile):
                    from model2hardware.fusion_storage import apply_fusion

                    proof = next(e for e in scenario.evidence if e.reference == FUSION_SPEC)
                    apply_fusion(ir, analysis, phase, proof)
                    analysis.formula_version = "m2-resource-32-fusion"
        else:
            apply_merge_storage(ir, analysis, phase, merge)
            analysis.formula_version = "m2-resource-22-merge-storage"
    elif runtime_profile is not None and isinstance(runtime_profile.activation, AddressProfile):
        analysis.formula_version = "m2-resource-21-active-addresses"
    elif runtime_profile is not None and isinstance(runtime_profile.activation, CountsProfile):
        analysis.formula_version = COUNTS_FORMULA_VERSION
    elif runtime_profile is not None and runtime_profile.activation is not None:
        analysis.formula_version = ACTIVATION_FORMULA_VERSION
    elif runtime_profile is not None and runtime_profile.is_hybrid:
        analysis.formula_version = CONSUMER_FORMULA_VERSION
    elif runtime_profile is not None and runtime_profile.is_weights:
        analysis.formula_version = READ_FORMULA_VERSION
    elif is_semantics:
        analysis.formula_version = OUTPUT_FORMULA_VERSION
    elif is_mla:
        analysis.formula_version = MLA_FORMULA_VERSION
    elif runtime_profile is not None:
        analysis.formula_version = CONV_FORMULA_VERSION if is_conv else KDA_FORMULA_VERSION
    return Artifact(
        schema_version="0.1.0-draft.1",
        contract_status="draft",
        purpose="model_analysis",
        semantic_coverage="not_verified",
        snapshot=sources.snapshot,
        scenario=scenario,
        ir=ir,
        analysis=analysis,
        runtime_bindings=[],
        device_recommendation=recommend(empty_catalog()),
    )
