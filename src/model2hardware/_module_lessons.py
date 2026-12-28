"""D06 teaching paths. Only attach checked, local engineering anchors."""

from typing import Any

from .contracts import Artifact

Step = tuple[str, str, dict[str, str]]
Record = dict[str, Any]

MLA: list[Step] = [
    (
        "准备查询",
        "把当前特征变成各头的查询 Q，再把部分权重吸收到查询侧。这样可以直接和压缩的键比较。",
        {"q_a_proj": "matmul", "q_absorb": "batched_matmul", "q_concat": "concat"},
    ),
    (
        "加入当前位置",
        "将当前特征投影、压缩并拼接成一条键值记录，"
        "追加到 KV 缓存。已有记录仍然保留，下一步可以继续查。",
        {
            "kv_a_proj": "matmul",
            "kv_concat": "concat",
            "cache_append": "cache_append",
            "latent_kv_write": "state_write",
        },
    ),
    (
        "给位置打分",
        "读取有效缓存，用查询和键做点积并缩放。屏蔽无效位置后，"
        "Softmax 把分数变成和为 1 的权重。当前位置也参与。",
        {
            "cache_read": "paged_kv_read",
            "qk": "batched_matmul",
            "valid_positions": "valid_prefix_mask",
            "softmax.divide": "divide",
        },
    ),
    (
        "取回内容",
        "按位置权重汇总压缩的值，再展开到各头，经过门控和输出投影，得到交回本层的注意力结果。",
        {
            "pv": "batched_matmul",
            "v_expand": "batched_matmul",
            "gate_mul": "multiply",
            "o_proj": "matmul",
        },
    ),
]
MOE: list[Step] = [
    (
        "选出专家",
        "路由器给 896 个候选专家打分。用加过偏置的分数选出前 16 个。偏置能改变入选名单。",
        {
            "router.projection": "matmul",
            "router.sigmoid": "sigmoid",
            "router.corrected": "add",
            "router.topk": "topk_indices",
        },
    ),
    (
        "分配权重",
        "根据入选编号取回加偏置之前的分数，归一化后再缩放。决定谁入选和决定每位专家贡献多少，是两个步骤。",
        {"router.gather": "gather", "router.renormalize": "divide", "router.scale": "scale"},
    ),
    (
        "处理选中分支",
        "把特征投影到专家处理的维度。16 个入选专家各自加工，"
        "结果按路由权重相加，再归一化并投影回主特征维度。",
        {
            "routed_down_proj": "matmul",
            "selected_experts.combine": "reduce_sum",
            "routed_up_proj": "matmul",
        },
    ),
    (
        "合并共享分支",
        "共享分支也处理本次输入，无需参加排名。把它的输出和路由分支的结果相加，得到前馈增量，再交给本层累加。",
        {"shared.down_proj": "matmul", "merge": "add"},
    ),
]


def _residual(first: bool, boundary: bool) -> list[Step]:
    steps: list[Step] = []
    if first:
        steps.append(
            (
                "准备注意力输入",
                "首层还没有已保存的层块。直接使用当前特征，跳过跨层打分，再归一化给注意力。",
                {"pre_attention.prefix_only": "identity", "pre_attention.cast_back": "cast"},
            )
        )
    else:
        steps.append(
            (
                "准备注意力输入",
                "取出已保存的层块和当前累积特征。先用归一化后的特征为各来源打分，"
                "用 Softmax 得到权重，再对原特征加权求和，归一化后送入注意力。",
                {
                    "pre_attention.sources": "stack",
                    "pre_attention.scores": "reduce_sum",
                    "pre_attention.softmax.divide": "divide",
                    "pre_attention.mix": "reduce_sum",
                    "pre_attention.cast_back": "cast",
                },
            )
        )
    if boundary:
        steps.append(
            (
                "保存并重置",
                "在注意力计算前，保存进入本层的原始累积特征，供后续汇聚。注意力计算完成后，直接以注意力结果开始新的累积。",
                {"block_write.copy": "block_write", "attention_prefix.reset": "identity"},
            )
        )
    else:
        steps.append(
            (
                "加入注意力结果",
                "把注意力结果加到原有累积特征上，得到新的 prefix。"
                "这里的 prefix 指当前层块的累积特征。",
                {"attention_prefix.add": "add"},
            )
        )
    steps.extend(
        [
            (
                "准备前馈输入",
                "累积特征已经改变。第二次 AttnRes 重新给各来源打分，"
                "用新权重混合原特征，归一化后交给前馈网络。",
                {
                    "pre_ffn.sources": "stack",
                    "pre_ffn.scores": "reduce_sum",
                    "pre_ffn.softmax.divide": "divide",
                    "pre_ffn.mix": "reduce_sum",
                    "pre_ffn.cast_back": "cast",
                },
            ),
            (
                "加入前馈结果",
                "将前馈增量加到当前累积特征上，供后续层或最终汇聚使用。这条跨层路径始终在处理同一个位置。",
                {"residual.add": "elementwise_add"},
            ),
        ]
    )
    return steps


def module_lessons(artifact: Artifact, lessons: Record) -> Record:
    nodes = {n.id: n for n in artifact.ir.nodes}
    chapters = lessons["chapters"]
    result: Record = {}

    def checked(root: str, steps: list[Step]) -> list[Record]:
        rows = []
        for title, text, anchors in steps:
            ids = []
            for suffix, op in anchors.items():
                key = root + "." + suffix
                n = nodes.get(key)
                if (
                    not n
                    or n.kind != "operator"
                    or n.operator != op
                    or n.support != "represented"
                    or n.parent_id != key.rpartition(".")[0]
                ):
                    return []
                ids.append(key)
            rows.append({"title": title, "text": text, "node_ids": ids})
        return rows

    for i, row in enumerate(chapters["layers"]["steps"]):
        layer, att, ffn, *boundary = row["node_ids"]
        chapter = chapters[layer]
        if chapter["status"] != "bound":
            continue
        paths: Record = {"AttnRes": checked(layer, _residual(i == 0, bool(boundary)))}
        if chapter["steps"][1]["template"] == "mla":
            paths["MLA"] = checked(att, MLA)
        elif chapters[att]["status"] == "bound":
            paths["KDA"] = [
                {k: s[k] for k in ("title", "text", "node_ids")} for s in chapters[att]["steps"]
            ]
        else:
            paths["KDA"] = []
        if chapter["steps"][4]["template"] == "moe":
            paths["MoE"] = checked(ffn, MOE)
        result[layer] = paths
    return result
