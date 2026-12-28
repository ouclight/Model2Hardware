"""D07 reading aids for verified Kimi reports. No lifetime or traffic estimation."""

from typing import Any

from .contracts import Artifact, Tensor

# The key distinguishes teaching purposes, independently of the five storage categories.
DESCRIPTIONS = {
    "input": (
        "输入编号",
        "本步入口",
        "输入的是当前位置的 Token 编号。查词嵌入表后，它才变成一行特征。",
    ),
    "feature": ("主特征", "当前生成步", "随网络逐层加工的激活。当前层的结果会参与后续计算。"),
    "weight": (
        "模型权重",
        "不同生成步可复用",
        "训练得到的参数，可用于不同输入。实际驻留位置和每步读取量要分别查看。",
    ),
    "view": (
        "权重视图",
        "与原权重共用存储",
        "从已有权重换一个角度取数。引用同一存储的视图不能重复计算容量。",
    ),
    "block": (
        "跨层块",
        "同一步内跨层复用",
        "保存进入块边界的累积特征，让本步后续的 AttnRes 再次取用。",
    ),
    "conv": ("短卷积历史", "跨生成步更新", "保留附近位置的信息，与当前投影一起参与短卷积。"),
    "recurrent": (
        "递推状态",
        "跨生成步更新",
        "KDA 将历史信息写进状态矩阵。本步修正后，下一步可以继续使用。",
    ),
    "kv": (
        "压缩 KV 缓存",
        "跨生成步更新",
        "MLA 保留每个位置的压缩键值。加入当前位置后，有效记录增加一条。",
    ),
    "index": (
        "控制与索引",
        "本步使用",
        "告诉算子取哪些数据或哪些位置有效。索引张量本身也是数据，与控制依赖边分开看。",
    ),
    "work": (
        "中间结果",
        "本步计算中使用",
        "参与局部运算的逻辑激活。可能与其他结果共用存储，也可能在融合内部使用。",
    ),
    "scores": (
        "词表得分",
        "本步选择前",
        "每个词表编号对应一个分数。后续贪心选择要找出分数最高的编号。",
    ),
    "output": (
        "输出编号",
        "本步出口",
        "本步选出的 Token 编号。若请求继续生成，它可以作为下一步的输入。",
    ),
}
STATE = {"conv_history": "conv", "recurrent": "recurrent", "latent_kv": "kv"}


def _classify(t: Tensor, category: str, op: str | None) -> str | None:
    if t.role == "input" and category == "input_output" and t.id.endswith(".token_id"):
        return "input"
    if category == "weight":
        if t.role == "weight":
            return "weight"
        if t.role == "intermediate" and op == "weight_view":
            return "view"
    if category == "persistent_state":
        for name, key in STATE.items():
            if (
                t.role == "state_input"
                and t.producer is None
                and t.id.endswith(f".attention.{name}.before")
            ):
                return key
            if (
                t.role == "state_output"
                and op == "state_write"
                and t.id.endswith(f".attention.{name}_write.out")
            ):
                return key
    if category != "activation" or not op:
        return None
    if t.role == "output":
        return {"argmax": "output", "identity": "scores"}.get(op)
    if t.role != "intermediate":
        return None
    if op == "block_write":
        return "block"
    if (
        op in {"active_slot_mapping", "valid_prefix_mask", "topk_indices"}
        or ".decode.metadata." in t.id
    ):
        return "index"
    if t.id.endswith(".lm_head.projection.out"):
        return "scores"
    if t.id.endswith(
        (
            ".embedding.lookup.out",
            ".pre_attention.cast_back.out",
            ".pre_ffn.cast_back.out",
            ".attention.o_proj.out",
            ".attention_prefix.reset.out",
            ".attention_prefix.add.out",
            ".residual.add.out",
            ".ffn.merge.out",
            ".ffn.down_proj.out",
            ".final_attnres.cast_back.out",
            ".output.final_norm.affine.out",
        )
    ):
        return "feature"
    return "work"


def data_guide(artifact: Artifact, guide: dict[str, Any] | None) -> dict[str, Any]:
    ir = artifact.ir
    storage = {s.id: s.category for s in ir.storages}
    ops = {n.id: n.operator for n in ir.nodes if n.support == "represented"}
    tags = {}
    for t in ir.tensors:
        op = ops.get(t.producer) if t.producer else None
        tag = _classify(t, storage[t.storage_id], op)
        if tag:
            tags[t.id] = tag

    # Select examples by exact identity, then require the expected semantic category.
    def examples(entries: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
        return [(label, key) for label, key, tag in entries if tags.get(key) == tag]

    root = artifact.scenario.id
    phase = root + ".decode"
    overview = examples(
        [
            ("输入编号", root + ".token_id", "input"),
            ("词嵌入表", phase + ".embedding.weight", "weight"),
            ("输入特征", phase + ".embedding.lookup.out", "feature"),
            ("寻址信息", phase + ".metadata.addressing.out", "index"),
            ("词表得分", phase + ".logits_processing.unexpanded.out", "scores"),
            ("下一编号", phase + ".sampling.argmax.out", "output"),
        ]
    )
    layers = {}
    saved = None
    for i, row in enumerate((guide or {}).get("layers", []), 1):
        layer = row["id"]
        if row["block"]:
            saved = (f"第 {i} 层保存的块", layer + ".block_write.copy.out", "block")
        att = layer + ".attention."
        mla = row["kind"] == "C"
        proj = att + ("q_a_proj" if mla else "q_proj")
        items = [
            ("注意力输入", layer + ".pre_attention.cast_back.out", "feature"),
            ("查询投影权重", proj + ".weight", "weight"),
            ("投影结果", proj + ".out", "work"),
        ]
        if saved:
            items.append(saved)
        if mla:
            items.append(("键投影视图", att + "w_uk.out", "view"))
        for name, tag in STATE.items():
            if (tag == "kv") == mla:
                title = DESCRIPTIONS[tag][0]
                items.extend(
                    [
                        (title + " · 读入", att + name + ".before", tag),
                        (title + " · 写回", att + name + "_write.out", tag),
                    ]
                )
        items.extend(
            [
                ("寻址信息", phase + ".metadata.addressing.out", "index"),
                ("专家编号", layer + ".ffn.router.topk.out", "index"),
                ("层输出", layer + ".residual.add.out", "feature"),
            ]
        )
        layers[layer] = examples(items)
    return {"tags": tags, "legend": DESCRIPTIONS, "overview": overview, "layers": layers}
