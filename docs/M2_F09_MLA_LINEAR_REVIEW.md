# M2-F09-H · KIMI 3 Decode 的 MLA 线性投影与切片

2026-12-25，用户整组采纳 F09-H-D01～D05。**显式 v15 已为 24 层共 120 个逻辑投影与 120 个下游视图记录条件 BF16 存储。** 第 1～3 节为基于 v14（`b31a058`）的独立核验，第 4 节是接入决策，第 5 节记录实施结果与图审入口。

## 1. 证据与适用条件

固定模型 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。沿用 F01 类型链及 [F07-E](M2_F07_ACTIVATION_SPEC.md) 的单请求、单行、未分片、NoPE、BF16 激活、TRITON_MLA、普通 eager CUDA 和无额外转换条件。假设原生调用成功、门控返回 BF16、无输出通信融合。未执行 GPU 推理，未选择具体设备或测量流间重叠。

零基层号为 3、7、…、91 和 92。逐层核对 120 份 BF16 权重头部，逻辑 kv_a_proj 对应 checkpoint 的 kv_a_proj_with_mqa。无对应 bias、weight_scale 或 weight_packed。形状如下，权重按 [输出宽度,输入宽度] 存储。

| 逻辑投影 | 输入宽度 | 输出宽度 | 逻辑读小计 B | 逻辑写小计 B |
|---|---:|---:|---:|---:|
| q_a_proj | 7168 | 1536 | 22034432 | 4224 |
| kv_a_proj | 7168 | 576 | 8257536 | 未知 |
| g_proj | 7168 | 12288 | 176175104 | 24576 |
| q_b_proj | 1536 | 18432 | 56626176 | 36864 |
| o_proj | 12288 | 7168 | 176185344 | 14336 |

读小计包含各自的权重。Q、KV 只在 q_a_proj 计一次原输入读取和一次合并写入。门投影另读相同输入。kv_a_proj 写保留 unknown，不能另加 1152 B。每层已有写小计 80000 B，24 层每 token 合计 1920000 B。各次写入发生在不同步骤，不能用其总和推算同时驻留容量、全局峰值或 HBM 流量。

### 1.1 权重合并和激活拆分

下表 K 表示固定 vLLM 的 `vllm/models/kimi_k3/nvidia/`，L 表示 `vllm/model_executor/`。

| 固定实现 | 依据 |
|---|---|
| K model.py 745–788、1023、1050–1057、1359–1363，L layers/linear.py 1595–1654 | 模型提供辅助流。Q、KV 和门权重依次合并，TP=1 时合并权重形状为 [14400,7168] |
| K mla.py 121、216–243、549–596 | 未量化且辅助流事件存在，单行小于 512。前 2112 行权重和后 12288 行权重分别用于主路径和门路径。事件不存在或达到阈值的合并输出不适用 |
| K mla.py 520–546、702–718，vllm/models/common/ops/fused_qk_rmsnorm.py 195–221 | 拆出 Q、KV latent 和共享 K。归一化按输入类型另分配。q_b_proj 后按头重塑，再沿末维拆分 |
| K mla.py 119–127、623–639 | 门控作用于展开结果，o_proj 读取门控后的激活。两案的 fused 和 materialized 只区分 sigmoid 中间量，均保留门投影的独立输出 |

### 1.2 专用分派和普通回退

K low_latency_gemm.py 115–141、392–401、561–570、594–599、649–684、696–725、739–758、910–938 按实际权重形状选表。审计读取固定源码的语法树，不导入或运行下载的代码。

- [2112,7168] 在 M=1 时，SM90 和 SM100 的候选为 CuTe。L kernels/linear/cute_dsl/skinny_gemm.py 213–262 要求输入和权重同型，按输入类型分配输出。SM103 和 SM107 的候选为 DSV3，调用方按输入类型分配并返回目标。均只证明成功返回时的存储类型。
- 门 [12288,7168]、Q 扩展 [18432,1536]、输出 [7168,12288] 均未命中三张专用表。四种形状也未命中普通 skinny 表。专用入口返回 None 时才走 F.linear，沿用 [F09-D](M2_F09_CONTRACTIONS_REVIEW.md) 的普通二维无偏置 BF16 条件。未将异常当成回退成功。
- 不从 BF16 输出推算内部乘法、累加或分块归约精度。无辅助流、合并输出、量化覆盖、其他形状或 provider 需单独核验。

## 2. 输出布局与视图

所有区间相对于各自输出起点，单位为字节，左闭右开。表中每个分配只计一次。

| 建议存储 ID 末段 | 有效容量 B | 关联视图 |
|---|---:|---|
| fused_qkv_a_proj.out.storage | 4224 | Q [0,3072)，KV [3072,4224)。KV 内 latent [3072,4096)，共享 K [4096,4224) |
| g_proj.out.storage | 24576 | 独立门输出 [1,12288] |
| q_b_proj.out.storage | 36864 | [1,18432] 与 q_heads 的 [96,192] 共用，q_nope 与 q_shared 按头交错 |
| o_proj.out.storage | 14336 | 独立输出 [1,7168]，送往 attention_prefix.add |

第 h 个头，0 ≤ h < 96，q_nope 占 [384h,384h+256)，q_shared 占 [384h+256,384h+384)。末头分别为 [36480,36736) 和 [36736,36864)。父视图和子切片分别检查覆盖，不能把两种描述相加。CSV 中 allocation_B 是所引存储的有效字节数，按 candidate_storage 去重。write_owner 指向已有写入归属。

## 3. 复现与结果

使用固定 F01 第四批 chain.json、F09-F 的 final/outputs.csv 与 `evals/m2/f09h_v14_inputs.json` 所列 v14 原始分析。使用新目录执行。

```bash
.venv/bin/python -m evals.m2.audit_f09_mla_linear --jobs 4 \
  --output-dir outputs/m2f09/mla-linear/recheck
.venv/bin/python -m pytest -q tests/test_f09_mla_linear.py
```

两案各 8 个场景的投影和视图一致，两轮输出逐字节一致。两案基准只在内存中试改存储引用，通过 WorkloadIR 图校验。每层 9 条原存储记录合为 4 条，全图由 17153 降至 17033，原 327 个未引用 ID 集合保持不变。未改写 Artifact 或状态。正式目录为 `outputs/m2f09/mla-linear/verified/`。

| 文件 | SHA-256 |
|---|---|
| projections.csv | `d0e7ca366cccbe425b56e559f9d3831f7530054a7cfd411a63e4e1775d2fa6e1` |
| views.csv | `7254925b77c9337aa113a5a17be539d35ee25e432a7e36a43de99e271666473c` |
| summary.json | `0e6993832a383b35cb3fa5f595c23d73f91bf55d3d53adc5f7d38b8a2fad31c0` |

## 4. 已采纳的 v15 接入决策

| 决策 | 接入范围 |
|---|---|
| F09-H-D01 | 两案显式 v15 继承 v14，新增公式版本。固定核验 F01、权重、辅助流事件、切片分派、归一化、门控和直接输出条件，缺失时拒绝套用 |
| F09-H-D02 | 120 个投影补条件 BF16 与 [1,N] 存储形状，逻辑形状不动。Q 和 KV 共用 4224 B，门输出独立。避免使用合并权重 ID 表示激活 |
| F09-H-D03 | 同步接入 120 个下游视图。kv_latent、kv_shared 引用合并行，q_heads、q_nope、q_shared 引用 q_b_proj。逻辑形状保留，注明有效形状、跨度和首末区间，不新增容量或访问 |
| F09-H-D04 | 维持算术、已有费用与未知状态。预计存储类型未知由 446 降至 326，计算和累加未知仍为 1324、1462。保留 partial、not_verified，未核验 BMM、注意力内部输出、工作区峰值 |
| F09-H-D05 | 新配置 16 组全字段对账，23 组旧配置兼容。覆盖合并与拆分混用、重复计费、引用冲突、首末头及末层。验证重复生成、往返、双浏览器别名导航与下载。融合基准单独图审 |

## 5. v15 产品接入与验收

显式 v15 在 v14 的基础上增加 `mla_linear_case=k3_split_mla_bf16_v1`，公式版本为 `m2-resource-27-mla-linear`。两案沿用 F01 类型链、F07 分投影条件及 v14 的所有已有计费。未修改 schema、CLI、UI 或默认计划。

`mla_linear_storage.py` 按固定哈希核验模型与 MLA 实现、权重加载、低延迟分派、归一化和 CuTe 源码。普通线性分派检查加入 [2112,7168] 和 [18432,1536]。检查全部层的权重、切片覆盖、消费者、旧引用和计费后，统一改写引用。四份激活容量使用 `F-C-MLA-LINEAR-1`。Tensor 的 stored_shape 给出有效形状，首末行区间和跨度记录在证据中。q_nope、q_shared 的跨度均为 384 B。

### 5.1 复现

在仓库根目录选择新目录。物化案使用配置名中的 materialized 替换 fused，并指定另一输出目录。

```bash
set -e
D=outputs/m2f09/example-mla-linear
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_mla_linear_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_mla_linear{,_product}.py
```

完整矩阵沿用 [F09-G 第 6.1 节](M2_F09_EXPERT_WORKSPACE_REVIEW.md#61-复现)。输入为第 3 节正式清单和 v14 原始分析，配置前缀为 mla_linear，产品输出根为 v15。兼容组增加 v14_fused 和 v14_materialized，使用原 expert_workspace 配置。导出、浏览器和交付收据置于 mla-linear/acceptance。备齐文件后执行以下核验。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v15/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_mla_linear_product.py "$D" "$mode" "$name" \
      > "$D/v15/audit/$mode-$name.json"
  done
done
.venv/bin/python evals/m2/audit_f09_delivery.py "$D" --version v15 \
  > "$D/mla-linear/acceptance/acceptance.json"
```

### 5.2 数据核验

16 个场景逐字段比对第 3 节独立清单和 v14，合计 1574704 行指标保持原值和状态。CSV 仅分析计划和根节点来源变化。每案共 17033 条存储记录，327 个未引用 ID 集合不变。1738 个收缩输出中，存储、计算与累加精度未知分别为 326、1324、1462。保留 partial 和 not_verified。未运行 GPU 推理，实际后端与完整峰值仍未知。

| 融合基准文件 | SHA-256 |
|---|---|
| analysis.json | `3b1e1decd850b90c7a6596698af496dcb406a7b5b65542e0635dc198c503fb67` |
| nodes.csv | `db4b46f2d834a0cbd443948f39628a2357d636ea644736d17020bca571fb15db` |
| report.html | `d0818c470e32843f3f8a54c2b69070bcc88e65a686f33b155519a0ad78a28716` |

23 组历史配置的场景、JSON 和 CSV 与原件逐字节一致。两案基准通过重复生成、往返与重复导出。六份离线报告通过 Chromium、Firefox 的功能与下载测试。两案基准每种浏览器各检查 196 个详情样例，包括第 3、91、92 层的 Q/KV 和按头切片双向导航。

<a id="53-待人工审阅"></a>

### 5.3 人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `d0818c47`）。以下保留原核验范围。

本批只审阅 `outputs/m2f09/mla-linear/acceptance/fused/baseline/report.html`，历史长度 4096，单请求目标 20 token/s。旧报告审阅状态独立保留。

1. 在记录检索中选择 Tensor，输入 `kimi3.decode.baseline.decode.layer.092.attention.q_a_proj.out`。核对 BF16、存储形状 [1,1536] 和共享容量 4224 B。点击关联存储，跳转 kv_shared.out，检查 [4096,4224) B。
2. 查看同层 q_nope.out，核对 [96,128] 和 384 B 行跨度。通过共享存储跳转 q_shared.out，查看 [96,64] 和末行 [36736,36864) B。两者都引用 36864 B 的 q_b_proj 输出。
3. 检查 g_proj 和 o_proj 的独立容量为 24576 B、14336 B。q_a_proj 写小计 4224 B，kv_a_proj 写仍未知。第 3、91 层可作对照。
