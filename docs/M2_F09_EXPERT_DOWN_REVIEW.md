# M2-F09-L · KIMI 3 Decode 专家 Down、路由加权与归并

2026-12-25，基线为显式 v18（`8448c01`）。**92 个 down_proj.out 均为加权前的逻辑结果。可确认写入工作区的是 weighted.out，归并后另行写出 combine.out。** 第 1～3 节记录独立静态核验，第 4 节的五项决策已由用户整组采纳。显式 v19 的接入结果与审阅入口见第 5 节。

## 1. 固定条件

固定 KIMI 3 快照 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。沿用 F07 单行直接归约、F08 专家格式和 F09-G 工作区条件。层号按零起点，0 层为 dense，1～92 层各选 16 个动态槽。融合和物化指 MLA 两种配置，专家路径相同。

限定普通 eager CUDA、单 rank、单 chunk、同步 NoDPEP Standard、BF16 激活、Marlin W4A16、有效 top-k、无额外填充、无 expert_map。假设原生调用成功，输入端不做路由加权，无 LoRA、post-GEMM2 hook 或额外转换，禁用原子累加，启用 FP32 归约。调用方提供匹配的连续输出目标。其他分支不能套用本结论。

## 2. 写出顺序和已有费用

以下 F 代表 `vllm/model_executor/layers/fused_moe/`，C 代表 `csrc/moe/`。4 份关键源码的哈希与核验行号见 summary.json 的 sources，工作区依据另见 F09-G。

| 固定实现 | 可确认的行为 |
|---|---|
| F 下 experts/marlin_moe.py 111–117、167–194、299、330–363、691–739 | GEMM2 以 SiTU 为输入，目标来自 intermediate_cache3。无 hook 时启用输出端加权。finalize_expert_output 回调进入 self.moe_sum，不能套用未传回调的 torch.sum 分支 |
| C 下 marlin_moe_wna16/ops.cu 394–407、483–510、634–640 | BF16 激活对应 BF16 输出类型。已有目标在检查后复用，FP32 归约暂存与结果分开 |
| 同目录 marlin_template.h 473–484、1368–1432、1472–1499、1656–1679 | 按排序表中的原槽索引读取 FP32 权重并转成输出类型。完成归约的投影值转为 BF16，在共享内存中重排，随后执行 __hmul2。只对有效行按原槽顺序写回带权值。非原子分支仅在最后一片写结果 |
| F 下 experts/marlin_moe.py 350–363、848–858，C 下 moe_align_sum_kernels.cu 467–538、830–849、943–1002 | 带权结果以 [1,16,3584] 视图交给 ops.moe_sum。无 expert_map 时不传 topk_ids。top-k=16 在满足对齐和步长条件时走动态向量分支，否则走标量分支。两者均以 float 累加，再转回 BF16 |
| F 下 experts/marlin_moe.py 663–668、modular_kernel.py 1273–1281、1596–1601 | 归并目标形状 [1,3584]。直接路径写到调用方目标，后续 routed_norm 消费结果。无需追加 finalize_copy |

### 2.1 每层数据边界

| 逻辑节点 | 逻辑形状 | 条件存储或内部值 | v18 读 / 写已知小计（B） |
|---|---|---|---|
| down_proj | [1,1,16,3584] | 计算 BF16、累加 FP32。加权前仅确认内部转换，不填独立存储 | 98304 / 114688 |
| weight_view | [1,1,16,1] | 复用路由输出的 16 个 FP32 概率，共 64 B | 未知 / 未知 |
| weighted | [1,1,16,3584] | BF16 工作区视图 [16,3584]，有效 114688 B | 未知 / 未知 |
| combine | [1,1,3584] | FP32 累加，BF16 目标 [1,3584]，有效 7168 B | 114688 / 7168 |

**写入只计一次。** down_proj 的写小计已含带权结果。92 层合计写入 10551296 B，combine 读取相同字节并写出 659456 B。weighted 写入保持未知，不能再加 10551296 B。路由权重的 64 B 表示唯一有效数据量，跨线程块重复加载、排序与填充访问未确定。combine 的 top-k ID 在 IR 中为控制依赖，不能据此追加一次 ID 读取。

槽 r 的权重偏移为 4r B，带权行相对 workspace2 的区间为 [7168r,7168(r+1)) B。以本次管理器申请起点为基准，16 行合计覆盖 [114688,229376) B，复用此前的 Gate/Up 区域。不要将这段数据加入已有的 311296 B 工作区申请。独立归并目标不与两块工作区合并。未确认跨层驻留、片上用量、溢出、全局峰值或物理 HBM 流量。

每层保留 176160768 MAC、352321536 投影 FLOPs、57344 个加权乘法、53760 个数学归约加法。归约采用 3584 × (16−1)，源码从零初始化不改变逻辑运算口径。1738 个收缩输出的存储、计算、累加类型未知数仍为 254、1324、1462。weighted 和 combine 都不属于这 1738 个输出。

## 3. 复核与产物

在仓库根目录使用已恢复的固定来源、F01 类型链、F09-F 清单与 v18 产物。复跑请选择新目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_expert_down --jobs 4 \
  --output-dir outputs/m2f09/expert-down/replay
```

`evals/m2/f09l_v18_inputs.json` 固定 16 份输入。脚本校验源码哈希与关键语句次序、368 组专家权重和 scale 记录、F09-G 复用时段、逻辑边、路由别名、精度、容量状态、读写与算术指标。每案 8 个场景共 1472 份逐层结果，按层完全相同，合并输出 92 行。两次独立生成逐字节一致。正式目录为 `outputs/m2f09/expert-down/verified/`。

| 文件 | SHA-256 |
|---|---|
| down.csv | `96ba30b7af582ffc13e464a9089ba98beae6af9cb14be8a44212960e9bfe7044` |
| slots.csv | `aab9c0690e1aeed36eb5ed1f19d6188256ddfd5072879ab785476fb83ffb66a5` |
| summary.json | `01d71ff9f73b83b1086c6508ab952ffba54112f71a01e512e9174334eacf0268` |

## 4. v19 接入决策（已采纳）

| 决策 | 建议 |
|---|---|
| F09-L-D01 | 两案显式继承 v18，增加固定的 Marlin 输出端加权和直接归并条件，独立公式版本，保留旧默认 |
| F09-L-D02 | 92 个 down_proj.out 说明内部 BF16 转换与加权顺序，保留未知独立存储类型、形状及容量。保留已有计算与累加精度 |
| F09-L-D03 | 92 个 weighted.out 标注条件 BF16 计算和存储、形状 [16,3584] 与 114688 B 有效视图。解释工作区复用，不新增独立工作区，不合并跨时段的存储 ID |
| F09-L-D04 | 92 个 combine.out 标注 FP32 归约累加、BF16 存储、形状 [1,3584] 与 7168 B 有效目标。保留原有算术和访问计费、控制依赖、未知项、partial 和 not_verified |
| F09-L-D05 | 全字段对账 16 个新场景、31 组历史配置，核验往返、重复生成、导出、双浏览器下载。抽看第 1、46、92 层的三个输出、权重视图与写入归属，融合基准单独人工审阅 |

## 5. 显式 v19 接入与验收

### 5.1 复现与边界

2026-12-25，显式 v19 继承 v18 两案，增加 `expert_down_case=k3_marlin_weighted_direct_v1`，公式版本为 `m2-resource-31-expert-down`。旧配置不会自动启用。以下命令在仓库根目录运行，复跑请选择未使用的目录。物化案改用 `kimi3_runtime_expert_down_materialized.json`。

```bash
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_expert_down_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output outputs/replay-f09l/kimi3_decode.json \
  --nodes-csv outputs/replay-f09l/kimi3_decode.nodes.csv
.venv/bin/python scripts/export_m3.py outputs/replay-f09l/kimi3_decode.json \
  --output-dir outputs/replay-f09l/report
```

`expert_down_storage.py` 复验固定源码、工作区、路由与控制依赖、旧费用及存储别名。92 层全部通过后，才更新每层三项输出与其关联存储。保留原有存储 ID、关系和未知项。两个新增容量规则按各视图的有效字节计算。

| 输出 | 规则 | 接入结果 |
|---|---|---|
| down_proj.out | 保留未知 | 说明加权前的内部转换，独立存储类型、形状、容量仍未知 |
| weighted.out | F-C-EXPERT-WEIGHTED-1 | BF16 计算与存储，16 × 3584 × 2 = 114688 B，复用 workspace2 |
| combine.out | F-C-EXPERT-COMBINE-1 | FP32 累加，BF16 存储，1 × 3584 × 2 = 7168 B，直接写入调用方目标 |

以上字节数不能跨时段或跨层相加推算驻留量。下游读取、算术计数、逻辑读写小计均不变，保留 partial 和 not_verified。

### 5.2 核验记录

`evals/m2/audit_f09_expert_down_product.py` 以第 3 节的独立清单和 v18 原件重建每个场景的预期数据。每案覆盖 S=0、4096、5758～5761、8192（20 token/s）和 S=4096（40 token/s）。每场景核对 276 个输出，存储总数保持 17033。16 个场景共 1574704 行指标与 v18 一致。CSV 仅变更计划名和根节点证据引用。

| 融合基准文件 | SHA-256 |
|---|---|
| analysis.json | `f2142b6295e6db79f386e7e836bd7ab86425bdd1601d6cbea10d121969060b54` |
| nodes.csv | `438f087e7b112f65f1e2fbd4bf7b9ebfbbade156ee94ab709acfb6f1406ff83d` |
| report.html | `80f33e30921f720228624746ed8efba2550379da538f0e52ae57b21462e8b3ef` |

31 组历史配置的场景、JSON、CSV 与旧版原件逐字节一致。两案基准重复生成、往返和重复导出一致。六份报告通过 Chromium 和 Firefox 的加载与下载核验。每种浏览器每案基准核对 271 个详情样例，包含 30 个新增样例。验收记录见 `outputs/m2f09/expert-down/acceptance/acceptance.json`，复核命令为 `.venv/bin/python evals/m2/audit_f09_delivery.py outputs/m2f09 --version v19`。

<a id="53-待人工审阅"></a>

### 5.3 人工审阅（已通过）

2026-12-28，用户确认过往待审内容均通过。v19 融合基准（SHA-256 前缀 `80f33e30`）与交付副本摘要一致。以下保留原审阅范围。

本次只审阅 `outputs/m2f09/expert-down/acceptance/fused/baseline/report.html`，S=4096，单请求目标 20 token/s。此前 v18 的确认仅覆盖当时的报告。

1. 以 Tensor 检索 `kimi3.decode.baseline.decode.layer.001.ffn.selected_experts.down_proj.out`。核对独立存储未知及加权前内部转换说明。查看 down_proj 的写入已知小计 114688 B。
2. 在同层查看 weight_view.out 与 weighted.out。前者的 FP32 权重与路由输出共享存储，后者为 BF16 [16,3584]。核对复用说明与有效容量，weighted 节点不重复收取写入。
3. 查看 combine.out 的 FP32 累加与 BF16 [1,3584] 目标，核对 combine 读取 114688 B、写入 7168 B 的已知小计。可用第 46、92 层交叉核对。
