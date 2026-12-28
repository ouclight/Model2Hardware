"""D08 reading order. Each frame references operators in the original graph."""

from typing import Any

from .contracts import Artifact

Frame = dict[str, Any]


def playback(artifact: Artifact, home: dict[str, Any]) -> dict[str, list[Frame]]:
    operators = {
        n.id: n.operator
        for n in artifact.ir.nodes
        if n.kind == "operator"
        and n.support == "represented"
        and n.parent_id == n.id.rpartition(".")[0]
    }
    tracks: dict[str, list[Frame]] = {}

    def frame(title: str, text: str, root: str, refs: dict[str, str]) -> Frame:
        keys = [root + "." + suffix for suffix in refs]
        if not all(operators.get(key) == op for key, op in zip(keys, refs.values(), strict=True)):
            keys = []
        return {"title": title, "text": text, "node_ids": keys}

    def add(key: str, frames: list[Frame]) -> None:
        if frames and all(f["node_ids"] for f in frames):
            tracks[key] = frames

    guide = home["layer_guide"]
    if not guide:
        return tracks
    rows = guide["layers"]
    sequence = []
    for number, row in enumerate(rows, 1):
        layer = row["id"]
        att = "MLA" if row["kind"] == "C" else "KDA"
        feed = "Dense" if row["kind"] == "A" else "MoE"
        boundary = row["block"]
        residual = {"residual.add": "elementwise_add"}
        summary = frame(
            f"第 {number} 层 · {att} + {feed}",
            (
                "保存进入本层的原始特征，注意力结果开启新块。"
                if boundary
                else "将注意力增量加回当前特征。"
            )
            + (
                "加上前馈结果后，交给最终汇聚。" if number == 93 else "加上前馈结果后，交给下一层。"
            ),
            layer,
            residual,
        )
        sequence.append(summary)
        topics = home["modules"][layer]
        for name, steps in topics.items():
            add(
                layer + "." + name,
                [
                    {
                        "title": s["title"],
                        "text": s["text"],
                        "node_ids": [k for k in s["node_ids"] if k in operators],
                    }
                    for s in steps
                ],
            )
        if not all(topics.values()):
            continue
        res = topics["AttnRes"]
        frames = [
            frame("准备注意力输入", res[0]["text"], layer, {"pre_attention.cast_back": "cast"})
        ]
        if boundary:
            frames.append(
                frame(
                    "保存跨层块",
                    "保留进入本层的原始特征，供本步后面的汇聚使用。",
                    layer,
                    {"block_write.copy": "block_write"},
                )
            )
        frames.extend(
            [
                frame(
                    att + " · 结合历史",
                    home["glossary"][att] + "这里查看注意力的输出投影。",
                    layer,
                    {"attention.o_proj": "matmul"},
                ),
                frame(
                    "更新累积特征",
                    "用注意力结果开始新的累积。" if boundary else res[1]["text"],
                    layer,
                    {"attention_prefix.reset": "identity"}
                    if boundary
                    else {"attention_prefix.add": "add"},
                ),
                frame("准备前馈输入", res[2]["text"], layer, {"pre_ffn.cast_back": "cast"}),
                frame(
                    feed + " · 加工特征",
                    guide["types"][row["kind"]]["ffn"],
                    layer,
                    {"ffn.down_proj": "matmul"}
                    if feed == "Dense"
                    else {
                        "ffn.merge": "add",
                        "ffn.shared.down_proj": "matmul",
                        "ffn.routed_up_proj": "matmul",
                    },
                ),
                frame("输出本层结果", res[3]["text"], layer, residual),
            ]
        )
        add(layer, frames)
    add("layers", sequence)
    if "layers" not in tracks:
        return tracks
    phase = artifact.scenario.id + ".decode"
    steps = home["steps"]
    add(
        "decode",
        [
            frame("查词嵌入表", steps[1]["text"], phase, {"embedding.lookup": "embedding_lookup"}),
            {
                **sequence[-1],
                "title": "经过 93 层",
                "text": steps[2]["text"] + "这里展示第 93 层出口。",
            },
            frame(
                "汇聚最终特征",
                steps[3]["text"],
                phase,
                {"output.final_norm.affine": "multiply", "final_attnres.cast_back": "cast"},
            ),
            frame(
                "给候选编号打分",
                steps[4]["text"],
                phase,
                {"lm_head.projection": "matmul", "logits_processing.unexpanded": "identity"},
            ),
            frame("选出下一个编号", steps[5]["text"], phase, {"sampling.argmax": "argmax"}),
        ],
    )
    return tracks
