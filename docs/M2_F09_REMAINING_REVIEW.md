# M2-F09-F · KIMI 3 Decode 收缩输出存储缺口审阅

2026-12-25，代码基线 `7dc8249`，两份显式 v12 配置。**906 个未知输出中，460 个具备条件 BF16 存储证据。v13 已接入其中的 276 个 KDA 投影。** 第 1～5 节记录接入前的独立审计。用户整组采纳第 4 节决策，实施及审阅入口见第 6 节。

## 1. 统计范围

KIMI 3 快照 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。单请求单步文本 Decode，继承 v12 全部前提。用 MAC 公式 F-C-CONTRACT-1 与四种算子类型的节点集合交叉检查，在 1738 个结果 Tensor 中筛选 storage_dtype 未知者。计算、累加类型未知分别为 1324 和 1462，三项有重叠。下列数字按单图计数，不跨场景累加。

| 模块 | 逻辑算子 | 数量 | 本轮结论 |
|---|---|---:|---|
| KDA | f_a_proj、b_proj | 138 | 合并行内 BF16 切片 |
| KDA | f_b_proj、o_proj | 138 | 两个独立 BF16 输出，其中 f_b 与 gate_heads 共用 |
| MoE 选中专家 | gate_proj、up_proj | 184 | BF16，按行跨步访问同一工作区 |
| MoE 选中专家 | down_proj | 92 | 写回前已融合路由加权，保留加权前存储未知 |
| KDA | recurrence.prediction、readout | 138 | 融合递推内部逻辑结果，不由最终 cast_back 反推存储 |
| MLA | q_a_proj、kv_a_proj、g_proj、q_b_proj、o_proj | 120 | 下一批核验分流、低延迟实现和普通线性调用边界 |
| MLA | q_absorb、v_expand | 48 | 需核验 bmm 目标布局、类型及预分配视图 |
| MLA | qk、pv | 48 | 需区分逻辑结果与分块中间量、归约结果 |
| 合计 | 18 个算子族 | **906** | 460 个有条件证据，另外 446 个保留未知 |

未知字段中包含可能从未独立写回的逻辑结果。仅凭计算类型或有效访问小计为零，不能赋予它们独立的存储容量。以上分类不改变 partial、not_verified 或完整峰值未知。

## 2. KDA 的 69 层投影

依据固定实现 `vllm/models/kimi_k3/nvidia/kda.py` 第 960～992 行、[F07 第 8 节](M2_F07_ACTIVATION_SPEC.md)、[F09-D 线性路径](M2_F09_CONTRACTIONS_REVIEW.md)。沿用 F01 普通 eager CUDA、单行、无分片、无 autocast、无自定义替换、线性调用成功的条件，排除专用低延迟投影及输出通信融合。逐层检查 8 份 BF16 权重头部，共 552 份。用于分派的物理权重形状为 [49376,7168]、[12288,128]、[7168,12288]，均未命中固定 skinny 表。计算与累加类型不变。

| 逻辑输出 | BF16 元素数 | 行内字节区间 | v12 状态 |
|---|---:|---|---|
| q_proj | 12288 | [0,24576) | 已有存储类型，归属整行写入 |
| k_proj | 12288 | [24576,49152) | 已有存储类型 |
| v_proj | 12288 | [49152,73728) | 已有存储类型 |
| g_proj | 12288 | [73728,98304) | 已有存储类型，output_gate_heads 视图 |
| f_a_proj | 128 | [98304,98560) | 待补，供 f_b_proj 读取 |
| b_proj | 96 | [98560,98752) | 待补，供 beta_sigmoid 读取 |

整行占 98752 B，六段连续且无填充。f_b_proj 从 f_a 读取 256 B，独立写入 24576 B，gate_heads 仅改变形状。o_proj 从 flatten 读取 24576 B，独立写入 14336 B。上述三笔写小计均已由 v12 计入。单层合计 137664 B，不能将六个切片、别名或各层有效载荷再加到常驻或峰值。qkv_stack 仍表示逻辑组合，不推断额外物化。

## 3. 专家输出为何要单独处理

适用条件为普通 Marlin W4A16、BF16 激活、同步 NoDPEP Standard、16 个选中槽、单 chunk、无 LoRA 和 post-GEMM2 hook、输入端不乘路由权重、归约直接写目标。见 [F07 第 7 节](M2_F07_ACTIVATION_SPEC.md) 和 [F08-B](M2_F08_OPERATOR_COVERAGE_SPEC.md)。

- `vllm/model_executor/layers/fused_moe/experts/marlin_moe.py` 第 111～196、645～665、691～739 行将 workspace2 传给 intermediate_cache13。GEMM1 使用 [16,6144]，GEMM2 复用同一块内存的前 114688 B。
- 同目录上级的 `activation.py` 第 361～380 行调用普通 situ_and_mul。`csrc/activation_kernels.cu` 第 500～516 行逐行取两半。对第 r 行（0 至 15），Gate 和 Up 的起点分别为 12288r 和 12288r + 6144 B，各取 6144 B。两者各有 98304 B 有效数据，物理上交替分布，不能切成两个连续的 98304 B 区间。
- `csrc/moe/marlin_moe_wna16/marlin_template.h` 第 1477～1485 行在写回前对已转换的结果乘路由权重。down_proj 的逻辑出口和 weighted 的写回边界必须分开。保留既有 down_proj 写小计 114688 B，不给 weighted 重复记写。

建议后续按调用和使用时段表征复用关系。GEMM1 的 196608 B 与带权 GEMM2 的 114688 B 不可作为同时存在的两份申请，也不能直接乘 92 得到常驻容量。暂不把这 184 个切片纳入 v13。

## 4. 已采纳的 v13 接入范围

| 决策 | 建议 |
|---|---|
| F09-F-D01 | 两份显式 v13 配置继承 v12，增加独立公式版本。逐层校验固定权重、普通线性分派、KDA 类型链和无填充条件，前提不符则拒绝。旧版不迁移。 |
| F09-F-D02 | 补全 69 × 4 个投影的条件 BF16 存储。保留三维逻辑形状，八个投影各自以 [1,宽度] 表述存储视图。收缩输出存储未知预计从 906 降到 630，计算和累加未知不变。 |
| F09-F-D03 | 每层六个切片共用 in_proj_qkvgfab.out.storage，记录半开区间和整行容量。迁移 output_gate_heads 的引用，移除被替代的六个占位。f_b_proj 与 o_proj 沿用各自 ID，保留 gate_heads 与 f_b_proj 的别名。验证无悬空引用，保持 schema。 |
| F09-F-D04 | 整行写只归 q_proj。其余读写、未知状态、算术、常驻与峰值口径保持原值。暂不接入专家工作区、递推内部和 MLA。 |
| F09-F-D05 | 新配置 16 场景逐字段对账，19 组历史兼容，检查分区、别名导航、重复生成、往返、双浏览器离线导出，融合基准单独图审。 |

## 5. 复核

依赖 F01 第四批 chain.json、[F09-E 第 6 节](M2_F09_FFN_REVIEW.md) 的 16 份 v12 结果和已恢复的固定来源。输入摘要在 `evals/m2/f09f_v12_inputs.json`。默认单进程，多进程时每个工作进程会独立展开一份完整 Artifact。使用新的输出目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_remaining --output-dir outputs/m2f09/remaining/check
.venv/bin/python -m pytest -q tests/test_f09_remaining.py
```

正式结果在 `outputs/m2f09/remaining/final/`。outputs.csv 记录各节点的现有存储 ID、别名、精度与候选布局，local_buffer 仅在单层单次调用内标识局部缓冲。空字段表示本次没有给出该项证据。无 GPU 实测。

两案各 8 个场景分类一致。两次生成的四份文件逐字节相同。

| 文件 | SHA-256 |
|---|---|
| families.csv | `e9fb4a2f84ff8d3c4a711fd095b2b514357ee7b2f4dc3d8d72084d965e7ebedd` |
| layouts.csv | `0c87f3723d7ff0a05121bf94a1cdea9e009680634003687590daeaf1ba09b19d` |
| outputs.csv | `785c3fe632ff24560e0a56fddc76195c31b48ec6802f3be67ef1e8a70303fa46` |
| summary.json | `7a5ecd303fa7eb532f04584444d5eab2509c6608eda07dd669febcd8e7ec11c9` |

## 6. v13 KDA 投影存储接入

仅显式选择 `kimi3_runtime_kda_projection_fused.json` 或 `kimi3_runtime_kda_projection_materialized.json` 启用。两案继承 v12 的 MLA 门控条件。新增配置值为 `k3_eager_bf16_qkvgfab_v1`，公式版本为 `m2-resource-25-kda-projection-storage`，容量公式为 `F-C-KDA-PROJ-1`。

每层 8 个投影保留逻辑形状 [1,1,n]，存储形状为 [1,n]。6 个切片与 output_gate_heads 共用 in_proj_qkvgfab.out.storage，按第 2 节的半开区间定位。整行有效容量为 49376 × 2 B，写入仍归 q_proj。f_b_proj、o_proj 各自保留原 ID 和独立容量，gate_heads 仍引用 f_b_proj。两条视图不另计容量，视图自身的形状和精度字段保持 v12 原值。专家工作区、MLA 及递推内部均未扩展。

### 6.1 复现

在仓库根目录使用新目录构建融合基准。另一案将配置名中的 fused 换成 materialized 并指定另一个目录。

```bash
set -e
D=outputs/m2f09/example-kda-projection
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_kda_projection_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_kda_projection_product.py tests/test_f09_remaining.py
```

完整矩阵沿用 [F09-E 第 6.1 节](M2_F09_FFN_REVIEW.md#61-复现)，使用第 5 节正式清单和 v12 原始数据。新配置前缀为 kda_projection，输出根为 v13。兼容组增加 v12_fused 与 v12_materialized，使用原 ffn 配置。兼容副本的分析 JSON 和节点 CSV 可用 gzip 无损压缩为同名 .gz 文件，验收按解压后内容计算 SHA-256。场景文件保留原格式。导出、重复导出、浏览器和交付收据置于 remaining/acceptance。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v13/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_kda_projection_product.py "$D" "$mode" "$name" \
      > "$D/v13/audit/$mode-$name.json"
  done
done
.venv/bin/python evals/m2/audit_f09_delivery.py "$D" --version v13 \
  > "$D/remaining/acceptance/acceptance.json"
```

### 6.2 数据核验

每个场景补全 276 个输出的条件 BF16 存储类型，共 552 个投影记录二维存储形状，69 个 output_gate_heads 引用迁移。存储记录从 17590 降到 17245，原有 327 个未引用 ID 集合不变。1738 个收缩输出中，存储、计算、累加精度的未知数依次为 630、1324、1462。16 组场景共 1574704 行指标，算术、常驻、读写小计与状态均保持原值。CSV 仅分析计划与根节点来源变化。完整峰值未知，继续保留 partial 和 not_verified。

| 融合基准文件 | SHA-256 |
|---|---|
| analysis.json | `2acbb6d9b82771e3f88e99a69856be7ffe20b36e56d02be40309f1d5b256a2e6` |
| nodes.csv | `85458cb07185957ea60fdf5c954360046967c5ac2a9ab4180e86b6d6ddd4c4b5` |
| report.html | `6ffc3ba829e8e77f3eb817ce4037645d17494c8fdbc74577df6a2f041a42c62c` |

19 组旧配置的场景、JSON 和 CSV 均与历史结果字节一致。两案基准重复构建、往返和重复导出一致。六份离线报告通过 Chromium 和 Firefox 功能及下载核验。每案基准每种浏览器检查 154 个详情样例，在第 0、46、90 层各验证三组投影与别名双向导航。

<a id="63-人工审阅"></a>

### 6.3 人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `6ffc3ba8`）。以下保留原核验范围。

仅本批 `outputs/m2f09/remaining/acceptance/fused/baseline/report.html` 通过本批图审。S=4096，20 token/s。旧报告审阅状态独立保留。

1. 记录检索选择 Tensor，输入 `kimi3.decode.baseline.decode.layer.090.attention.f_a_proj.out`。核对逻辑形状 [1,1,128]、存储形状 [1,128]、BF16 及 [98304,98560) B。
2. 点击关联的存储，核对 98752 B 和 7 个引用。跳转 b_proj.out，检查 [98560,98752) B。回到同一存储检查 g_proj.out 与 output_gate_heads.out。
3. 检查 f_b_proj.out 与 gate_heads.out 共用 24576 B，o_proj.out 独立占 14336 B。核对写小计仅由 q_proj、f_b_proj 和 o_proj 分别承担。第 0、46 层可作对照。
