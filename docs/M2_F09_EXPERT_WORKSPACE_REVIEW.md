# M2-F09-G · KIMI 3 Decode 选中专家投影与工作区复用

2026-12-25，用户整组采纳 F09-G-D01～D05。**显式 v14 已接入 92 层共 184 个 Gate/Up 输出的条件 BF16 存储，保留 92 个加权前 Down 输出的存储未知。** 第 1～5 节记录 v13（`e752f39`）上的独立核验，第 6 节记录产品接入与图审入口。

## 1. 适用条件与证据

固定 KIMI 3 快照 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。只讨论单请求、单步、单行、单 chunk、未分片文本 Decode。继承 F01 逐层类型链及 v13 的普通 eager CUDA、Marlin W4A16、BF16 激活、同步 NoDPEP Standard、有效 top-k 与无额外填充假设。排除输入端路由加权、LoRA、post-GEMM2 hook、原子累加和额外转换。假设原生调用成功、FP32 归约启用，最终归约直接写入调用方提供的连续目标。

复用 [F07 第 7 节](M2_F07_ACTIVATION_SPEC.md)、[F08-B](M2_F08_OPERATOR_COVERAGE_SPEC.md) 和 [F09-F 第 3 节](M2_F09_REMAINING_REVIEW.md)。下表行号均指上述固定 vLLM 源码。F 表示 `vllm/model_executor/layers/fused_moe/`，C 表示 `csrc/moe/marlin_moe_wna16/`。

| 源码 | 核验结果 |
|---|---|
| F 下 experts/marlin_moe.py 638–668、691–739 | workspace13 取 16 × max(3072,3584)，workspace2 取 16 × max(6144,3584)。传给 Marlin 时工作区参数交换，intermediate_cache13 指向 workspace2 |
| F 下 modular_kernel.py 1211–1281、utils.py 302–310 | 单 chunk 的 common_workspace 取工作区与输出需求的较大值。归约直接写外部目标时仍保留该申请。连续视图通过扁平前缀截取并重塑 |
| vllm/v1/worker/workspace.py 31–34、190–220、253–269 | 同时请求的视图按传入次序排列，各按 256 B 对齐。实际预留可能来自更大的已有分配 |
| F 下 experts/marlin_moe.py 111–196、303–352，C 下 ops.cu 483–510、640 | 两次 GEMM 传入已有目标，原生绑定检查 CUDA、连续性和形状后使用并返回该目标。没有提供目标时的另行分配不适用于本案 |
| F 下 activation.py 361–380，csrc/activation_kernels.cu 500–516 | SiTU 从每一行依次读取 Gate 和 Up，各 3072 个 BF16 元素 |
| C 下 marlin_template.h 1470–1499 | 按路由行索引写回，GEMM2 在写回前乘路由权重。行号代表 top-k 槽，不指定固定专家编号 |

核对 368 组专家参数与 scale 记录，即每层 w13、w2 各两项。三路逻辑权重都依据同一组 INT32 top-k 索引选择，路由权重视图为 FP32。每路 gather 的已有读取小计为 16 × 3584 × 3072 × (1/2 + 1/32) = 93585408 B，未重复计入激活。

## 2. 两种偏移基准与复用时段

每层一次调用申请两个同时存在的工作区视图。workspace13 占 114688 B，workspace2 占 196608 B，对齐填充为 0 B，总请求 **311296 B（304 KiB）**。下表字节区间相对本次管理器请求起点，采用左闭右开区间。步骤 0～3 依次为 GEMM1、SiTU、GEMM2 和归约，表示依赖顺序，不代表实测周期。

| 有效内容 | 区域 | 使用步骤 | 字节区间 | 有效字节 |
|---|---|---|---|---:|
| Gate/Up | workspace2 | [0,2) | [114688,311296) | 196608 |
| SiTU 结果 | workspace13 | [1,3) | [0,98304) | 98304 |
| 带权 Down | workspace2 | [2,4) | [114688,229376) | 114688 |

**相对 workspace2 自身**，GEMM1 形成 [16,6144]，行跨度 12288 B。第 r 行的 Gate 为 [12288r,12288r+6144)，Up 为 [12288r+6144,12288r+12288)，0 ≤ r < 16。每个逻辑视图有效数据 98304 B。若误按两个连续半区划分，第 0 行 Up 将被错误定位到第 8 行 Gate。32 段逐行检查无重叠、无空洞。

SiTU 最后一次读取后，带权 Down 以 [16,3584] 覆盖 workspace2 前 114688 B。余下 81920 B 在此步骤没有新结果。前后两次用途共享字节且时段不相交。Gate/Up 和带权 Down 的形状、行跨度、有效时期均不同，不应在导航中表示成三个同时有效的互相别名。

## 3. 已有计费及未知项

| v13 逻辑节点 | 读小计 B | 写小计 B | 说明 |
|---|---:|---:|---|
| gate_proj | 7168 | 196608 | 已覆盖整块 Gate/Up 输出 |
| up_proj | 未知 | 未知 | 保留原状态，不追加另一笔写入 |
| situ.cast_back | 196608 | 98304 | 消费合并行并生成激活 |
| down_proj | 98304 | 114688 | 现有写小计覆盖融合加权后的输出 |
| weighted | 未知 | 未知 | 加权前的独立存储缺少证据 |
| combine | 114688 | 7168 | 归约目标独立，未加复制对照费用 |

每次调用的两块工作区仅计一次，跨层复用与并发预留取决于实际调度。不能将 304 KiB 乘以 92 推算常驻容量，也不能作为全模型临时峰值。另有 7168 B 归约目标、排序和锁等对象。

特别地，C 下 ops.cu 501–510 在本条件下另行申请 FP32 归约临时量。当前分块 M=8，令 L 为 sorted_token_ids 的分配长度，S 为 SM 数，N 为本次 GEMM 输出宽度（6144 或 3584），则单次申请为 8 × min(N × L, S × 4 × 8 × 256) B。系数 8 来自每元素 4 B 和该分块的双倍申请，max_thread_n=256 见 csrc/quantization/marlin/marlin.cuh 第 28 行。L 不能直接取有效槽数 16，S 未指定，保留数值未知。未推断跨调用的峰值或实际 HBM 流量。

## 4. 已采纳的 v14 接入决策

| 决策 | 接入范围 |
|---|---|
| F09-G-D01 | 两案显式 v14 继承 v13，新增公式版本。固定核验 F01、Marlin、SiTU、工作区管理器、权重绑定及直接归约条件。条件缺失拒绝套用，历史版本不迁移 |
| F09-G-D02 | 只补 184 个 Gate/Up 输出的条件 BF16 存储。逻辑形状保留 [1,1,16,3072]，stored_shape 为 [16,3072]。证据注明非连续视图、相对偏移 0 或 6144 B、跨度 12288 B 与 16 行。保留 BF16 计算和 FP32 累加 |
| F09-G-D03 | 每层用 selected_experts.gate_up_proj.out.storage 表示 GEMM1 时段的一份有效激活，容量 196608 B，替换两个占位。记录复用时段，不再增加一份 workspace2 容量。该 ID 只表示本层的逻辑结果，不声称 92 份同时驻留。维持现有 schema |
| F09-G-D04 | Down、weighted、SiTU 和归约出口存储字段保持原值。保留所有计费、未知状态及 partial、not_verified。不引入工作区峰值。预计收缩输出存储未知从 630 降到 446，计算与累加未知仍为 1324、1462 |
| F09-G-D05 | 新配置 16 组全字段对账，21 组历史兼容。检查首尾槽、行跨度、错误复用、引用与既有费用。验证重复生成、往返、双浏览器导航与离线下载。融合基准单独图审 |

## 5. 复现与结果

使用固定的 F01 第四批 chain.json、F09-F 的 final/outputs.csv 和 v13 的 16 份原始分析。输入清单为 `evals/m2/f09g_v13_inputs.json`。默认使用单进程，指定 --jobs 4 可并行读取四份完整分析。输出必须使用新目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_expert_workspace --output-dir outputs/m2f09/expert-workspace/check
.venv/bin/python -m pytest -q tests/test_f09_expert_workspace.py tests/test_f09_remaining.py
```

两案各 8 个场景的 276 个逻辑投影逐项一致。两份基准在内存中替换候选引用后通过 WorkloadIR 和图校验，存储记录由 17245 降到 17153，327 个未引用 ID 集合不变。该试验只验证引用结构，不写回原件。

正式目录 `outputs/m2f09/expert-workspace/verified/`。两次生成四份文件逐字节一致。projections.csv 中 Down 行的候选字段留空。slices.csv 和 windows.csv 描述一次调用，不跨层求和。

| 文件 | SHA-256 |
|---|---|
| projections.csv | `d7c84aee6b8b7e4e5f8f682145ff5f7fd3a60a1c7a1fffcd1f15a92ed2a90f6d` |
| slices.csv | `60bea56a47fc510411bf0066e7bab3e72ce1b5ba336d8890dd9c0c4c00a46219` |
| summary.json | `6129b2210575920973f5f922921b2b0e08c7601b38e83bc74b56ed90788d7ddc` |
| windows.csv | `c3ed5296e47d2e3c1f24a16b6541730533868afb9d9a4009d19aca037b61d9ba` |

## 6. v14 产品接入

两案通过 `expert_workspace_case=k3_marlin_bf16_strided_v1` 显式启用，公式版本为 `m2-resource-26-expert-workspace`。沿用 v13 固定配置、F01 条件链、F05 权重绑定和 F08 格式核验。新增源码校验复用 mla_memory_sources、marlin_native_sources 和 expert_compute_sources 三份固定收据。未修改 schema、CLI、UI 或历史配置。

`expert_workspace.py` 先检查全部层的路由、消费关系、形状、状态、费用及使用时段，再替换存储引用。combine 依赖 top-k 索引恢复请求顺序，算术归约只使用 weighted。每层以 `gate_up_proj.out.storage` 替换 Gate 和 Up 两个占位，容量公式为 `F-C-EXPERT-PROJ-1`。stored_shape 描述有效元素，实际行跨度见 Tensor 证据。带权 Down 复用的字节不形成第三个同时可用的别名。

### 6.1 复现

在仓库根目录使用新目录。物化案将配置名中的 fused 换成 materialized，另选输出目录。

```bash
set -e
D=outputs/m2f09/example-expert-workspace
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_expert_workspace_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_expert_workspace{,_product}.py
```

完整矩阵沿用 [F09-F 第 6.1 节](M2_F09_REMAINING_REVIEW.md#61-复现)。输入为第 5 节正式清单与固定 v13 结果。新配置前缀为 expert_workspace，输出根为 v14，兼容组新增 v13_fused 和 v13_materialized，使用原 kda_projection 配置。导出、浏览器和交付收据置于 expert-workspace/acceptance。备齐这些文件后执行以下命令。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v14/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_expert_workspace_product.py "$D" "$mode" "$name" \
      > "$D/v14/audit/$mode-$name.json"
  done
done
.venv/bin/python evals/m2/audit_f09_delivery.py "$D" --version v14 \
  > "$D/expert-workspace/acceptance/acceptance.json"
```

### 6.2 数据核验

16 个场景逐字段对照 v13 与独立切片清单，每个场景存储记录由 17245 降至 17153，327 个未引用 ID 集合不变。1738 个收缩输出中，存储、计算、累加精度未知分别为 446、1324、1462。共 1574704 行指标保持原值和原状态。CSV 仅分析计划和根节点来源变化。保留 partial、not_verified，未执行 GPU 推理。

| 融合基准文件 | SHA-256 |
|---|---|
| analysis.json | `a3f0de8733c3340e5186eede7aaf613e2fe9c3601f3c7794eae3a2a4bf341e5e` |
| nodes.csv | `99593259924d1e5cd83e0eda0bededf7257d842d37bc67f98f4670bc5a427adb` |
| report.html | `c43446f94ebd284691172a5835c4ba6bdacc61d49e243e2e08443ec7d2c54226` |

21 组旧配置的场景、JSON 和 CSV 均与历史结果逐字节一致。两案基准通过重复生成、往返和重复导出。六份离线报告通过 Chromium 和 Firefox 功能及下载检查。两案基准在每种浏览器各检查 163 个详情样例，包括 3 层 Gate/Up 视图的双向导航。

<a id="63-待人工审阅"></a>

### 6.3 人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `c43446f9`）。以下保留原核验范围。

仅审阅 `outputs/m2f09/expert-workspace/acceptance/fused/baseline/report.html`，历史长度 4096，单请求目标 20 token/s。

1. 记录检索选择 Tensor，输入 `kimi3.decode.baseline.decode.layer.092.ffn.selected_experts.gate_proj.out`。核对逻辑形状 [1,1,16,3072]、存储形状 [16,3072]、存储 BF16、累加 FP32。首行 [0,6144) B，行跨度 12288 B。
2. 点击共享存储，核对 196608 B 和两个引用。跳转 up_proj.out，核对首行 [6144,12288) B、末行 [190464,196608) B。可在第 1、11 层复查。
3. 核对 gate_proj 写小计 196608 B，up_proj 写未知。down_proj.out 存储仍未知。确认详情说明带权结果的复用条件和总峰值未知。
