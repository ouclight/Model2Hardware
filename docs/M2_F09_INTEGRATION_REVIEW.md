# M2-F09-A · KIMI 3 Decode 集成审阅记录

2026-12-24，核验主线版本 `97fe8cff051159e0d20c12bd792d46063d2887d3`。**显式 v8 的既有结果可稳定复现，M2 暂不具备全量关闭条件。** 保持 `partial`、`not_verified`。本轮不修改产品数值，不生成新 HTML，不扩展已审阅报告的适用范围。

## 1. 范围与结果

- KIMI 3 固定快照 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 固定提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，文本单请求、单步 Decode、未分片、greedy。公式 `m2-resource-20-decode-counts`。两种配置只改变 MLA 门控 sigmoid 是否单独物化。
- 从合并后的代码重新生成 S=0、4096、5758、5759、5760、5761、8192，目标 20 token/s，另测 S=4096 的 40 token/s。两案共 16 组，场景、完整 JSON、CSV 与 F08 原始产物逐字节相同。基准各重复一次，validate 往返一致。默认、C5、v2～v6、v7 两案共 9 组回归一致。
- 按 I03 重建 I04 预期，核对 1574704 行指标及 259120 条算子记录。复核叶级公式和父级 MAC、FLOPs、逻辑读写加法。另从持久对象反向追踪至祖先，逐节点核对每组 18392 个驻留指标的已知字节与完整性状态。

| S=4096、20 token/s 的根节点已知小计 | 融合 | 单独物化 |
|---|---:|---:|
| MAC | 114661310464 | 114661310464 |
| FLOPs | 278447371371 | 278447371371 |
| 驻留 B | 1560602590336 | 1560602590336 |
| 逻辑读 B | 137650994132 | 137651583956 |
| 逻辑写 B | 532963332 | 533553156 |

两案读、写各差 589824 B。速率翻倍不改变单步费用。根节点五项完整值仍为 null。特殊操作只在同类叶间核验，不把比较、解码、整数与超越函数合并。上述数字不能用于宣称实测 HBM 流量、端到端时延或硬件最低规格。

## 2. 证据与实现

以下为各阶段的代表入口。完整证据文件摘要、规格、实现及测试路径见 `outputs/m2f09/integration/evidence-final.json` 的 evidence。F02～F08 分别核对历史报告原件、回执及规格内的完整摘要。人工结论来自对应阶段的用户确认，不由脚本产生。

| 阶段 | 核验依据 | 代表实现与测试 | 结论边界 |
|---|---|---|---|
| F01 | M2 分析规格第 4 批，chain.json | f01_analysis.py、conv_proof.py、test_f01_analysis.py | 原条件表未自动选择后端。F02 后显式继承 k3_f01_eager_marlin_v1，见第 4 节 |
| F02 | KDA 卷积 v2，f1ac946d | conv_access.py、test_conv_access.py | 卷积、状态写回与索引归属 |
| F03 | MLA v3，f5778497 | mla_cache.py、test_mla_cache.py | 有效 KV 与吸收投影，不证明所有索引步骤 |
| F04 | 语义 v4，1190353f | routing_access.py、test_routing_access.py | 仅核验选定 Norm、路由和 greedy 输出路径 |
| F05 | 权重 v5，d028e685 | weight_reads.py、test_weight_reads.py | 基础驻留和必要权重读取，不外推额外副本 |
| F06 | 状态与分页 v6，4c8bf3cb | hybrid_capacity.py、test_hybrid_pool.py | 单请求块余量、有效元数据，未确定全池容量 |
| F07 | 激活访问 v7，116008df | attention_boundaries.py、test_attention_boundaries.py | 分区和部分边界流量，未确定全局临时峰值 |
| F08 | 算子 v8，1d4c8222 | selection_counts.py、test_f08_topk.py | 专家解码、同型透传、Top-K。已签核融合基准，保留 25 个占位 |

## 3. 驻留去重

逐个 storage 收集生产者、消费者及其祖先，同一 ID 对同一节点只贡献一次。共核对 2507 个持久对象。327 个对象不能直接通过 Tensor 找到归属，包括 184 个专家 scale、138 个条件零副本、2 个首层未用参数和 3 个混合页余量。w13 的两个分区共享对象，w2 独立。162 个状态各有更新前后两个别名。缺少归属应报错。

- 权重已知字节为 1559965580416。有效状态按 69 × (221184 + 6291456) + 24 × (S + 1) × 1152 核对。请求块字节为 (4 + floor(S / 5760)) × 159252480，已包含有效状态。根驻留小计为权重加请求块。
- S 从 5759 增至 5760 时，有效状态增加 27648 B，请求块却增加 159252480 B。表中余量包括 KDA 页内填充、未用层及 MLA 尾页。
- 每组驻留指标 14302 个 known、4090 个 incomplete。已知驻留不含临时峰值。完整池和额外副本未知时保留不完整状态。

| S | 有效状态 B | 余量 B | 请求块 B |
|---:|---:|---:|---:|
| 0 | 449399808 | 187610112 | 637009920 |
| 4096 | 562646016 | 74363904 | 637009920 |
| 5759 | 608624640 | 28385280 | 637009920 |
| 5760 | 608652288 | 187610112 | 796262400 |
| 8192 | 675892224 | 120370176 | 796262400 |

## 4. 未闭合项

**M0-03 与 Q01/Q03。** 16195 个算子叶中，24 个 MLA cache_read 和 1 个 metadata.addressing 仍为 unsupported。两类节点已有部分字节，MAC、FLOPs 和特殊操作均未知。对有效位置、页号、槽位、掩码、索引扩展、无效行和重复访问还缺独立语义与计数依据。固定 vLLM 路径的证据不能延伸为完整外部 FLA 或 Transformers 执行环境验证。

**M0-04 与 Q02/Q04。** F01 的条件表覆盖 187 次 AttnRes 调用的参数存储类型。逐层核对第 1～92 层合并输入、输出、residual.add 和后续调用归属。第 92 层接 final_attnres。共享与路由合并结果的逻辑形状为 [1,1,7168]，已有 14336 B 条件写小计，但 92 个 merge.out 的 storage_dtype 和 stored_shape 仍为空。需要将生产端证据和实际物化条件分开核对，不能从字节数或消费者指针补齐精度。

1738 个收缩输出中，1369 个存储类型、1324 个计算类型、1462 个累加类型未知。字段有交集。格式叶、视图等还可能没有独立存储或不涉及累加，不能把所有空字段都当作待填数值。

**M0-05 与 Q05。** 融合基准按叶统计如下，读写两列分别为 unknown / incomplete 的数量。AttnRes 统计 pre_attention、pre_ffn 和 final_attnres，前缀、残差与块写单列在明细内。一个融合边界可能已由别的叶承担费用，因此不可用未知叶数估计缺失字节。

| 范围 | 叶数 | 读 | 写 | 收缩计算 / 累加类型未知 |
|---|---:|---:|---:|---:|
| AttnRes | 5024 | 4279 / 745 | 4837 / 187 | 无收缩 |
| FFN | 5443 | 3139 / 1476 | 3508 / 1107 | 555 / 555 |
| KDA | 4416 | 138 / 759 | 483 / 276 | 552 / 690 |
| MLA | 1104 | 408 / 216 | 432 / 168 | 216 / 216 |
| 全图（含其他模块） | 16195 | 8165 / 3201 | 9461 / 1741 | 1324 / 1462 |

单独物化案的 24 个 sigmoid 读写各从未知转为不完整。完整访问量和全局临时峰值仍缺少足够的物化与生命周期依据。旧版和重复导出一致仅证明可复现。

## 5. 建议处理顺序

1. **优先核对 25 个寻址占位。** 共用一套页号、有效行与索引规则，逐层对照 93 条控制边和 224 条有效字段记录。先补 S=0、5759、5760、无效槽位、重复页和未用行样例，分清已计长度加法、已计访存和新增整数操作。未经证据确认的步骤保留未知。
2. 核对 92 个 merge.out 的条件精度与物化说明，随后按收缩类型归并剩余精度缺口。独立存储、逻辑类型与寄存器计算分别处理。
3. 对 AttnRes、FFN 等已融合区域先区分内部边和真正未计的独立访问，再对齐临时对象生命周期与重叠条件。未闭合时保留小计，不推断全局峰值。

本轮只做集成核验。新计数口径或产品语义变化另行评审。未开展 M4 需求换算、完整运行时映射或时延预测。

## 6. 复核方法

本轮数据保存在 `outputs/m2f09/integration/`。下面的 Bash 示例用于在新目录重跑。需要已恢复的来源、F01 条件表、F02～F08 的历史报告与回执、F08 的 I03 和 I04 原始数据。历史输出不随 Git 分发，缺少这些文件时只能重建当前分析，不能确认与原件一致。

```bash
set -euo pipefail
py=.venv/bin/python
D=outputs/m2f09/replay
P=outputs/m2f08/integration/decode_counts/verified
I03=outputs/m2f08/integration/mla_format/verified
mkdir -p outputs/m2f09
mkdir "$D"
generate_case() {
  local base=$1 name=$2
  shift 2
  "$py" -m model2hardware scenario "$@" --output "$base/scenario-$name.json"
  "$py" -m model2hardware build-kimi3 "$@" --output "$base/$name/kimi3_decode.json" \
    --nodes-csv "$base/$name/kimi3_decode.nodes.csv"
}
for mode in fused materialized; do
  B=$D/$mode
  mkdir "$B"
  for name in baseline first history rate s5758 s5759 s5760 s5761 repeat; do
    s=4096
    rate=20
    case "$name" in
      first) s=0 ;;
      history) s=8192 ;;
      rate) rate=40 ;;
      s57*) s=${name#s} ;;
    esac
    generate_case "$B" "$name" --runtime-profile "evals/m2/kimi3_runtime_counts_$mode.json" \
      --history-tokens "$s" --target-tokens-per-second "$rate"
    cmp "$P/$mode/scenario-$name.json" "$B/scenario-$name.json"
    "$py" evals/m2/audit_f08_decode_counts.py "$I03/$mode/$name" "$B/$name" "$mode" \
      --output-dir "$B/ledger/$name"
    diff -qr "$P/$mode/ledger/$name" "$B/ledger/$name"
    "$py" evals/m2/audit_f09_integration.py "$B/$name" "$P/$mode/$name" > "$B/capacity-$name.json"
  done
  "$py" -m model2hardware validate "$B/baseline/kimi3_decode.json" --output "$B/roundtrip.json"
  cmp "$B/capacity-baseline.json" "$B/capacity-repeat.json"
done
mkdir "$D/compatibility"
generate_case "$D/compatibility" default --target-tokens-per-second 20
for pair in c5:baseline v2:conv v3:mla v4:semantics v5:weights v6:hybrid \
            fused:activation_fused materialized:activation_materialized; do
  generate_case "$D/compatibility" "${pair%:*}" --target-tokens-per-second 20 \
    --runtime-profile "evals/m2/kimi3_runtime_${pair#*:}.json"
done
"$py" evals/m2/audit_f08_decode_matrix.py "$D" > "$D/matrix.json"
"$py" evals/m2/audit_f09_evidence.py "$D" > "$D/evidence-final.json"
```

本次 evidence-final.json 两次生成逐字节一致，SHA-256 为 `ed3cb3074924334b1560c2efbdc1abda0210a12ba3f3d47ac17ea1b6b0550466`。摘要包含所引用的文档和代码版本，后续修改这些文件会改变摘要。

工程预检通过 2024 项测试，Ruff、mypy、元数据 695/695 项和 311 份来源哈希均通过。人为引入的跨层消费者错接、w13 重复计费和不完整驻留误标均被拒绝。2026-12-25，用户确认第 4、5 节的缺口与处理顺序审阅通过（原交付文件 SHA-256 前缀 `1579c95a`）。本轮不申请 M2 全量签核。
