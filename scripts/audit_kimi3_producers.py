"""C7 static producer evidence audit, separate from product resource accounting."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from model2hardware.cli import json_text, load_artifact, write_output
from model2hardware.contracts import Artifact
from model2hardware.kda_convolution import _total, audit_kimi3_convolution
from model2hardware.kda_producer_sources import RECEIPT, verify
from model2hardware.runtime_profile import DEFAULT_PROFILE
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_COMMIT,
    _manifest_records,
    _read_verified,
)
from model2hardware.source_ids import MODEL_COMMIT

KDA = "vllm/models/kimi_k3/nvidia/"
LAYERS = "vllm/model_executor/layers/"
GPU = "vllm/v1/worker/gpu/"
# Human-reviewed statements against immutable source bytes; not a generic code interpreter.
FACTS = (
    (
        "block_allocation",
        GPU + "block_table.py",
        60,
        100,
        "BlockTables 的 StagedWriteTensor 为 INT32，input_block_tables=zeros_like；"
        "INT64 slot_mappings 是另一缓冲区。",
    ),
    (
        "staged_allocation",
        GPU + "buffer_utils.py",
        169,
        205,
        "StagedWriteTensor 的 GPU 分配沿用显式传入的 dtype。",
    ),
    (
        "gather",
        GPU + "block_table.py",
        160,
        214,
        "默认 gather 写入 input_block_tables 并返回切片，不改变存储 dtype。",
    ),
    (
        "runner",
        GPU + "model_runner.py",
        1665,
        1695,
        "V1 GPU runner 非 PCP 分支调用默认 gather_block_tables；结论限此 runner。",
    ),
    (
        "runner_handoff",
        GPU + "model_runner.py",
        2030,
        2055,
        "runner 将 block_tables 交给 model_state.prepare_attn。",
    ),
    (
        "hybrid_handoff",
        GPU + "model_states/mamba_hybrid.py",
        340,
        365,
        "普通非 align hybrid 路径向 build_attn_metadata 传递相同 block_tables。",
    ),
    (
        "common_metadata",
        GPU + "attn_utils.py",
        520,
        595,
        "block_tables[i] 成为 CommonAttentionMetadata.block_table_tensor；"
        "复用时调用 update_block_table。",
    ),
    (
        "decode_slice",
        KDA + "kda_metadata.py",
        276,
        370,
        "KimiK3 普通非投机 Decode 使用 block_table_tensor[:,0]。",
    ),
    (
        "graph_allocation",
        "vllm/v1/attention/backends/gdn_attn.py",
        214,
        235,
        "继承的 non_spec_state_indices_tensor 明确分配为 torch.int32。",
    ),
    (
        "graph_copy",
        KDA + "kda_metadata.py",
        560,
        580,
        "FULL CUDA Graph Decode 将索引复制进上述缓冲区后切片。",
    ),
    (
        "reuse_metadata",
        "vllm/v1/attention/backends/gdn_attn.py",
        754,
        807,
        "update_block_table 普通路径切片；staged decode 复制到 INT32 缓冲区。",
    ),
    (
        "consumer",
        KDA + "kda.py",
        1490,
        1535,
        "decode_conv_indices 对非投机索引再切片，传入卷积；packed 输出 empty_like 原投影。",
    ),
    (
        "projection_constructor",
        KDA + "kda.py",
        625,
        683,
        "TP=1 packed 投影输出四个 HD、D、H 分片；compressed-tensors 路径按 16 对齐。",
    ),
    (
        "projection_split",
        KDA + "kda.py",
        925,
        1005,
        "普通路径调用 in_proj_qkvgfab 再 split；前三个 HD 合成 mixed_qkv；f_a 再过 f_b。",
    ),
    (
        "quantization_method",
        LAYERS + "quantization/compressed_tensors/compressed_tensors.py",
        159,
        188,
        "无 quant scheme 且无 transform 时返回 UnquantizedLinearMethod。",
    ),
    (
        "ignore_scheme",
        LAYERS + "quantization/compressed_tensors/compressed_tensors.py",
        1000,
        1040,
        "命中 should_ignore_layer 则返回空 quant scheme。",
    ),
    (
        "ignore_match",
        LAYERS + "quantization/compressed_tensors/utils.py",
        53,
        110,
        "ignore 支持名字/regex 及融合分片映射；不能仅按全局 MXFP4 格式判断 KDA。",
    ),
    (
        "no_transform",
        LAYERS + "quantization/compressed_tensors/transform/linear.py",
        196,
        240,
        "transform_config=None 不产生变换 scheme。",
    ),
    (
        "linear_apply",
        LAYERS + "linear.py",
        159,
        244,
        "未量化线性层按后端选择 GEMM 或 batch-invariant 实现；权重 dtype 不是输出证据。",
    ),
    (
        "linear_dispatch",
        LAYERS + "utils.py",
        861,
        893,
        "平台、linear_backend 和环境开关影响实现；本次不自动选 GPU 型号或后端。",
    ),
    (
        "skinny_output",
        "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py",
        219,
        260,
        "skinny GEMM 检查输入/权重格式，并用 a.dtype 分配输出。",
    ),
    (
        "flashinfer_output",
        "vllm/utils/flashinfer.py",
        39,
        55,
        "FlashInfer BF16 包装器显式要求 out_dtype=bfloat16；不是运行时实测。",
    ),
    (
        "low_latency_output",
        KDA + "low_latency_gemm.py",
        712,
        760,
        "低时延优化的准入要求 BF16 输入和权重；DSV3 输出使用 x.dtype。",
    ),
    (
        "overlap_gate",
        KDA + "low_latency_gemm.py",
        1004,
        1040,
        "投影 overlap 优化限定 TP=8；本次 TP=1 不选择该分支。",
    ),
    (
        "input_dependency",
        KDA + "ops/attn_res.py",
        195,
        230,
        "AttnRes 输出沿用 prefix dtype；还需跨层生产链证据，不能由配置直接填 BF16。",
    ),
)


def projection_geometry(heads: int, dim: int) -> dict[str, Any]:
    if any(type(n) is not int or n <= 0 for n in (heads, dim)):
        raise ValueError("positive integer projection dimensions required")
    unpadded = 4 * heads * dim + dim + heads
    return {
        "tp": 1,
        "logical_shards": [heads * dim] * 4 + [dim, heads],
        "padding_elements": -unpadded % 16,
        "packed_elements": unpadded + (-unpadded % 16),
        "qkv_elements": 3 * heads * dim,
        "alignment_elements": 16,
        "formula": "TP=1: 4*H*D+D+H; padding=(-unpadded)%16; mixed_qkv=3*H*D",
        "storage_dtype": None,
        "payload_bytes": None,
        "condition": "固定 compressed-tensors 配置、无额外在线量化/transform 覆盖的普通投影",
    }


def audit(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
    receipt_path: Path = RECEIPT,
) -> dict[str, Any]:
    supplemental = verify(sources_root, receipt_path)
    base = audit_kimi3_convolution(
        artifact, sources_root=sources_root, manifest_path=manifest_path, profile_path=profile_path
    )
    _, original = _manifest_records(manifest_path)
    runtime_root = sources_root / "runtimes/vllm" / RUNTIME_COMMIT
    records = {r["path"]: r for r in supplemental["files"]}
    evidence = {}
    for key, name, first, last, statement in FACTS:
        row = records.get(name) or original["runtime/" + name]
        raw = _read_verified(runtime_root / name, row["sha256"], row["bytes"])
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("producer evidence line range outside source: " + key)
        evidence[key] = {
            "path": name,
            "url": row["url"],
            "sha256": row["sha256"],
            "lines": [first, last],
            "statement": statement,
        }
    config_row = original["model/config.json"]
    config = json.loads(
        _read_verified(
            sources_root / "models/moonshotai/Kimi-K3" / MODEL_COMMIT / "config.json",
            config_row["sha256"],
            config_row["bytes"],
        )
    )
    quant = config["text_config"]["quantization_config"]
    if (
        quant["quant_method"] != "compressed-tensors"
        or "re:.*self_attn.*" not in quant["ignore"]
        or quant.get("transform_config")
    ):
        raise ValueError("projection quantization evidence changed")
    boundaries = base["convolution_boundaries"]
    for boundary in boundaries:
        indices = [r for r in boundary["reads"] if r["buffer"] == "state_index"]
        if len(indices) != 1 or indices[0]["elements"] != 1:
            raise ValueError("unexpected ordinary Decode index boundary")
        indices[0].update(
            storage_dtype="INT32",
            bytes_per_element=4,
            bytes=4,
            formula="1 active request * 4 B (unique logical boundary payload)",
            reason=None,
        )
        indices[0]["evidence_keys"] = [
            "block_allocation",
            "decode_slice",
            "graph_allocation",
            "graph_copy",
            "reuse_metadata",
            "consumer",
        ]
        boundary["read_total"] = _total(boundary["reads"])
        boundary["producer_scope"] = "已核验 V1 GPU runner / 普通 Decode / 非 align / 非投机"
        dims = boundary["dimensions"]
        boundary["projection"] = projection_geometry(dims["H"], dims["D"])
    return {
        "purpose": "developer_kda_producer_audit",
        "report_version": "m2c7-producer-audit-1",
        "formula_ref": "docs/M2_MODEL_ANALYSIS_SPEC.md#c7投影与状态索引生产端证据",
        "profile": base["profile"],
        "profile_sha256": base["profile_sha256"],
        "input_snapshot": base["input_snapshot"],
        "input_scenario_unchanged": base["input_scenario_unchanged"],
        "supplemental_sources": supplemental,
        "supplemental_receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        "model_quantization_evidence": {"source": config_row, "quantization_config": quant},
        "evidence": evidence,
        "convolution_evidence": base["evidence"],
        "convolution_boundaries": boundaries,
        "product_metrics_modified": False,
        "complete_runtime_analysis": False,
        "access_unit": base["access_unit"],
        "summary": {
            "kda_layers": len(boundaries),
            "convolution_read": _total([a for b in boundaries for a in b["reads"]]),
            "convolution_write": _total([a for b in boundaries for a in b["writes"]]),
            "index_read_bytes": 4 * len(boundaries),
            "scope": "仅上述 runner 的卷积 kernel 唯一边界 payload；非 HBM 或模块总流量",
            "aggregation_warning": "不叠加 C6/C5；未更改递推区域；同一 index 在不同融合边界"
            "的必要读取应分别计费，不是全图只读一次，也不计 kernel 内重复加载。",
        },
        "open_technical_questions": {
            "projection_output_dtype": "量化排除及输出 shape 已核验；未闭合所有层输入 dtype、"
            "实际线性后端/运行覆盖。BF16 分支证据不等于全图输出 BF16。",
            "input_conversion": "若原投影为 BF16，to(BF16) 无 dtype 转换；否则需转换。"
            "本批不选择条件，不填写物化/字节或临时峰值。",
            "runner_scope": "索引 INT32 仅声明本批逐文件核验的 V1 GPU runner 链；"
            "不把它扩为所有 runner/平台/投机/align 分支。产品 profile 未新增 runner 选择。",
            "product_integration": "需独立融合区域唯一归属和旧参数计划替换；不直接回填产品。",
            "pool_and_lifetimes": base["open_technical_questions"]["pool_and_lifetimes"],
        },
    }


def audit_csv(report: dict[str, Any]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["record_kind", "node_id", "details_json"])
    writer.writerow(
        [
            "context",
            "",
            json_text({k: v for k, v in report.items() if k != "convolution_boundaries"}).strip(),
        ]
    )
    for boundary in report["convolution_boundaries"]:
        writer.writerow(["boundary", boundary["node_id"], json_text(boundary).strip()])
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    args = parser.parse_args()
    report = audit(
        load_artifact(args.input),
        sources_root=args.sources_root,
        manifest_path=args.manifest,
        profile_path=args.profile,
        receipt_path=args.receipt,
    )
    write_output(args.output, json_text(report))
    write_output(args.csv, audit_csv(report))
    print(json_text(report["summary"]), end="")


if __name__ == "__main__":
    main()
