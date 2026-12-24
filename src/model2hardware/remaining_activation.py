"""F07-F conditional boundaries outside AttnRes, KDA, MLA and MoE."""

from pathlib import Path

from model2hardware.activation_liveness import Row, inventory, load_reference, peak
from model2hardware.dispatch_sources import run as dispatch_sources
from model2hardware.linear_path_sources import addressing_sources, output_sources
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_MODEL,
    _manifest_records,
    _read_verified,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

GPU = "vllm/v1/worker/gpu/"
PROOFS = {
    RUNTIME_MODEL: [
        (225, 305),
        (793, 817),
        (951, 957),
        (1011, 1018),
        (1194, 1210),
        (1324, 1324),
        (1632, 1644),
    ],
    "vllm/model_executor/layers/vocab_parallel_embedding.py": [(90, 91), (527, 530)],
    "vllm/model_executor/layers/activation.py": [(184, 202)],
    "vllm/kernels/vllm_c.py": [(15, 44)],
    GPU + "model_runner.py": [
        (277, 284),
        (1402, 1404),
        (1473, 1496),
        (1572, 1591),
        (1646, 1652),
        (1703, 1751),
        (2048, 2086),
    ],
    GPU + "model_states/interface.py": [(247, 267)],
    GPU + "input_batch.py": [(29, 35), (426, 469), (488, 514)],
    GPU + "states.py": [(49, 53), (68, 70)],
    GPU + "sample/sampler.py": [(130, 160), (340, 357)],
    GPU + "sample/states.py": [(16, 27)],
    GPU + "sample/gumbel.py": [(239, 243), (272, 275), (324, 360), (441, 486)],
}


def evidence(root: Path) -> list[Row]:
    _, records = _manifest_records(DEFAULT_MANIFEST)
    for loader in (output_sources, addressing_sources, dispatch_sources):
        for r in loader(root)["files"]:
            records["runtime/" + r["path"]] = r
    result = []
    for name, lines in PROOFS.items():
        record = records["runtime/" + name]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / name, record["sha256"], record["bytes"]
        )
        if max(end for _, end in lines) > len(raw.splitlines()):
            raise ValueError("incomplete remaining evidence")
        result.append(dict(path=name, sha256=record["sha256"], lines=lines))
    return result


def plan(history: int) -> Row:
    """Additional logical transfers only. Runtime events are not new IR leaves."""
    if type(history) is not int or history < 0:
        raise ValueError("invalid history")
    hidden, half, logits = 7168 * 2, 33792 * 2, 163840 * 2
    dense = "layer.000.ffn."
    return dict(
        selected=False,
        direct_embedding={"input_ids.long": [4, 8], "embedding.lookup": [8, hidden]},
        dense={
            dense + "gate_proj": [hidden, 2 * half],
            dense + "situ.cast_back": [2 * half, half],
            dense + "down_proj": [half, hidden],
        },
        dense_views={"gate": [0, half], "up": [half, 2 * half]},
        hidden_selection={"hidden_states[logits_indices]": [hidden + 8, hidden]},
        # Keep the common portion distinct from a conditional previous-token transfer.
        combine_common={"indices_and_lengths": [8 + 8 + 4 + 4 + 4, 8]},
        previous_token_if_generated=[8, 4] if history else None,
        sampler_gathers={"positions": [8 + 8, 8], "input_ids": [8 + 4, 4]},
        gumbel_source_fields={
            "expanded_idx_mapping": 8,
            "temperature": 4,
            "seed": 8,
            "position": 8,
        },
        dense_usage=peak(
            [("input", 0, 1), ("packed", 0, 2), ("situ", 1, 3), ("delta", 2, 3)],
            {"input": hidden, "packed": 2 * half, "situ": half, "delta": hidden},
        ),
        output_usage=peak(
            [
                ("normalized", 0, 1),
                ("logits", 0, 2),
                ("logits", 1, 2),
                ("partials", 1, 3),
                ("result", 2, 3),
            ],
            {"normalized": hidden, "logits": logits, "partials": 160 * (4 + 8), "result": 8},
        ),
    )


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, digest, config = load_reference(path, root)
    expected = dict(
        first_k_dense_replace=1,
        hidden_size=7168,
        intermediate_size=33792,
        hidden_act="situ",
        vocab_size=163840,
    )
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected dense or output configuration")
    rows, _ = inventory(data)
    covered = {
        "KDA",
        "MLA",
        "MoE",
        "pre_attention",
        "pre_ffn",
        "final_attnres",
        "residual",
        "attention_prefix",
        "block_write",
    }
    prefix = data.scenario.id + ".decode."
    leaves = {r["node_id"].removeprefix(prefix): r for r in rows if r["module"] not in covered}
    history = data.scenario.history_tokens
    blocks = 3 + history // 5760 + 1
    address = leaves["metadata.addressing"]
    if (
        len(leaves) != 29
        or address["support"] != "unsupported"
        or (address["read_subtotal"], address["write_subtotal"])
        != (84 + 4 * blocks, 44 + 4 * blocks)
        or leaves["lm_head.projection"]["storage_id"]
        != leaves["logits_processing.unexpanded"]["storage_id"]
    ):
        raise ValueError("unexpected remaining leaf set, metadata or logits alias")
    case = plan(history)
    summary: Row = dict(
        operators=len(leaves),
        unsupported=sum(r["support"] == "unsupported" for r in leaves.values()),
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    for j, direction in enumerate(("read", "write")):
        summary["existing_" + direction + "_subtotal_bytes"] = sum(
            r[direction + "_bytes"]
            if r[direction + "_status"] == "known"
            else r[direction + "_subtotal"] or 0
            for r in leaves.values()
        )
        summary["dense_additional_" + direction + "_bytes"] = sum(
            v[j] for v in case["dense"].values()
        )
    return dict(
        scope="F07-F",
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        artifact_sha256=digest,
        history_tokens=history,
        profile_sha256=data.scenario.formats_and_conditions["runtime_profile_sha256"].value,
        sources=evidence(root),
        summary=summary,
        leaves=leaves,
        case=case,
        assumptions=[
            "单行普通 eager、TP=1、直接文本 INT32 输入，无多模态或预计算嵌入。"
            "每对数值为逻辑读、写字节。",
            "BF16 合并 gate/up，CUDA SiTU 融合。"
            "仅 gate_proj 代表合并投影，权重与后继 AttnRes 读取沿用原归属。",
            "非分片高级索引物化一次。"
            "最终 vllm_c Norm、LM head 和贪心两级归约沿用原边界，止于 INT64 结果。",
            "无草稿，单个有效 logits。"
            "仅有上一生成 token 且 S 不小于 prefill_len 时追加交接。首步来源未知。",
            "采样字段按源码列举，未推断编译消除或重复加载。索引初始化、设备传输与持久更新未计。",
            "局部区间仅含所列必要使用，未确定真实释放、额外物化或全局峰值。",
        ],
    )
