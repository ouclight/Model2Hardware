# M2-F09-I · KIMI 3 Decode 的 MLA 批量矩阵乘输出

2026-12-25，显式 v15 基线 `76b9760`。**24 层的 48 个批量矩阵乘（BMM）输出与 24 个 flatten 视图可在下述条件下记录 BF16 存储。** 两次 BMM 的访问均已由 F03 计入。第 4 节已整组采纳，显式 v16 的实施和人工审阅入口见第 5 节。

## 1. 固定证据和适用范围

沿用 [F03-C3 冷加载](M2_F03C_INTEGRATION_SPEC.md)、[F07-E 激活边界](M2_F07_ACTIVATION_SPEC.md) 和 [F09-H 分投影](M2_F09_MLA_LINEAR_REVIEW.md)。限定单请求、单行、单步文本 Decode，TP=DCP=1，NoPE、普通未量化冷加载、TRITON_MLA、BF16 激活和缓存。假设 CUDA eager 原生稠密调用成功，无 autocast、编译改写、dtype 覆盖或自定义算子替换。v15 的两种 sigmoid 物化条件都在 BMM 之后。

| 来源 | 固定 commit |
|---|---|
| KIMI 3 | `c7945ea0e737dcaddd22c68ddb7639b1407c081c` |
| vLLM v0.34.0 | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| PyTorch 2.14.0 | `2b3ec34829036a65cd9d1398ea72a0167dc37470` |

核对第 3、7、…、91、92 层的 kv_b_proj.weight 头部。每层 [24576,512]、BF16、25165824 B。两路权重使用同一份存储，逐头验证覆盖、偏移和步长。重载、预处理缓存、额外分片及其他后端超出本批范围。源码和头部摘要见 summary.json，复用既有来源收据。

下表 K 表示 vLLM 的 `vllm/models/kimi_k3/nvidia/`，A 表示 PyTorch 的 `aten/src/ATen/`。

| 固定源码位置 | 核验内容 |
|---|---|
| K mla.py 445–466、529–546、702–723 | W_UK_T、W_UV 源于同一权重。切出 q_nope 并转置，BMM1 新建结果，再转置交给 q_concat |
| K mla.py 802–811、ops/fused_mla_key_concat_kv_cache.py 267–272、313–326 | BF16 缓存分支的查询按 BMM1 输出类型分配 |
| vllm/v1/attention/backends/mla/triton_mla.py 286–297、365–378 | latent O 和 LSE 都按查询类型分配，二者独立返回。分块中间量的 FP32 不改变出口契约 |
| K mla.py 492–498、541–546、669、723–751 | DCP=1，V 扩展只接收 latent O 和 W_UV，通过 out 参数写入预分配 attn_out 的转置视图 |
| A native/native_functions.yaml 1352–1377、native/LinearAlgebra.cpp 289–329 | 普通 bmm 委托 bmm.out。元函数校验批次数与收缩维度，并按第二操作数的选项设置输出。两个右操作数均为 BF16 |
| A native/cuda/Blas.cpp 63–92、653–695、733–770、796–802 | beta=0、alpha=1。当前布局通过输入及目标步长分支，按 96 个头分派 bgemm。未计旧目标的内容读取 |
| A cuda/CUDABlas.cpp 255–268、302–317、611–635、751–766、920–928，cuda/detail/CublasLtUtils.h 298–338 | TunableOp 关闭时，普通 cuBLAS 和 cuBLASLt 的同型 BF16 分支请求 FP32 计算。未确认实际库算法、内部乘法和归约策略，保留计算与累加字段未知 |

## 2. 布局与计费

### 2.1 按头计算

请求批次为 1，BMM 的批次轴来自 96 个注意力头。下表步长按元素计，假设普通连续基址和默认稠密输出。单例轴的步长仅用于追踪这一调用路径。

| 项目 | q_absorb | v_expand |
|---|---|---|
| 左输入形状 | [96,1,128] | [96,1,512] |
| 左输入步长 | [192,18432,1] | [512,49152,1] |
| 右权重形状 | [96,128,512] | [96,512,128] |
| 权重步长、偏移 | [131072,512,1]，0 | [131072,1,512]，65536 |
| 调用目标形状 | [96,1,512] | [96,1,128] |
| 调用目标步长 | [512,512,1] | [128,12288,1] |
| 每头有效输出 | 1024 B | 256 B |
| 输出有效容量 | 98304 B | 24576 B |

q_nope 的每头步长为 384 B，其中 256 B 参与 BMM1，其余 128 B 由 q_shared 用于拼接。BMM2 的目标来自 [1,12288] 预分配区，按 [1,96,128] 重塑后转置。flatten 继续引用这一存储。

layouts.csv 中的 m、n、k 与 lda、ldb、ldc 是 ATen 交换左右操作数后、调用 bgemm 时的参数。两案均使用行主序输出分支，BMM1 为 N/N，BMM2 为 T/N。输入准备未触发 clone，目标未触发额外回拷。此结论止于 ATen 准备阶段。底层库可能调整单例维度的 leading dimension，内部重排、临时量和实际 HBM 流量均未知。

### 2.2 已有计费

每次 BMM 含 96 × 128 × 512 = 6291456 MAC，FMA 按 2 FLOPs 计。每次读取权重的有效载荷为 12582912 B。

| 每层单步 | 激活读 B | 含权重读 B | 写 B | 输出归属 |
|---|---:|---:|---:|---|
| q_absorb | 24576 | 12607488 | 98304 | 独立输出，交给 q_concat |
| v_expand | 98304 | 12681216 | 24576 | 预分配 attn_out，与 flatten 共享 |

24 层共 301989888 MAC、603979776 FLOPs、逻辑读 606928896 B、写 2949120 B，全部已计。pv 的已有写入 98496 B 包括 latent O 的 98304 B 和 LSE 的 192 B。v_expand 只读前者。q_concat 的 110592 B 读包括 q_absorb 结果和独立的 12288 B 共享 Q。保留 flatten 访问未知，未追加复制或填零。未把跨层写入之和当作临时峰值。

## 3. 复现与结果

在仓库根目录运行。依赖 F01 第四批、F09-F 的 final/outputs.csv 与 `evals/m2/f09i_v15_inputs.json` 固定的 16 个 v15 原始分析。输出须为新目录，默认单进程，可选 4 个进程并行读取。

```bash
.venv/bin/python -m evals.m2.audit_f09_mla_bmm --jobs 4 \
  --output-dir outputs/m2f09/mla-bmm/recheck
.venv/bin/python -m pytest -q tests/test_f09_mla_bmm.py
```

两案各 8 个场景的 48 行投影清单逐项一致，两轮输出逐字节一致。两案基准仅在内存中试填候选类型、有效形状和容量，通过 WorkloadIR 图校验。17033 条存储记录和 327 个未引用 ID 不受影响。正式目录为 `outputs/m2f09/mla-bmm/verified/`。

| 文件 | SHA-256 |
|---|---|
| projections.csv | `c4b2d6c50b58a8a1e53c166d39487eb0b42d6e7490bfa85bba6b8ef9bbcf7355` |
| layouts.csv | `f714b39e8d2bba4f8c2e24c75e0734497ba5776de819c022323c897a6106539e` |
| summary.json | `a9b91c17f5de4cba0544afbb5cfc7c08d74c75d405a60d99b8a2d23f91a81624` |

## 4. v16 接入决策（已采纳）

| 决策 | 建议 |
|---|---|
| F09-I-D01 | 显式 v16 两案继承 v15，新增公式版本。核对固定源码、冷加载权重、未分片 BF16、单行步长和直接写入条件，缺失时拒绝套用 |
| F09-I-D02 | 只补 24 个 q_absorb 和 24 个 v_expand 的 BF16 输出，stored_shape 分别为 [96,512]、[96,128]。沿用原 storage ID，容量分别为 98304 B、24576 B。保留逻辑形状，证据列明三维调用形状和头间步长 |
| F09-I-D03 | 同步为 24 个 flatten 视图记录 BF16 和 [1,12288]。与 v_expand 共享同一目标，不新增存储、流量或驻留。不提前修改 pv、q_concat 或注意力内部节点 |
| F09-I-D04 | 维持 F03/F07 原费用、全部指标状态、partial 和 not_verified。预计收缩输出存储类型未知由 326 降至 278，计算与累加未知仍为 1324、1462。没有 Profiling 或完整峰值结论 |
| F09-I-D05 | 16 组新配置全字段对账，25 组旧配置兼容。覆盖权重偏移、输入跨度、LSE 排除、预分配写入及 flatten 双向导航。验证重复生成、往返和双浏览器下载。融合基准单独图审 |

## 5. v16 产品接入与验收

两案分别继承 v15，显式增加 `mla_bmm_case=k3_cold_mla_bmm_bf16_v1`，公式版本为 `m2-resource-28-mla-bmm`。默认计划、schema、CLI 和 UI 保持兼容。

`mla_bmm_storage.py` 复用上游 MLA、PyTorch 固定来源和 F03 冷加载视图校验，另校验查询拼接及 Triton MLA 两份源码的摘要。逐层核对权重头部、视图、生产消费关系、已有费用与存储归属。全部检查通过后才更新 72 个 Tensor 和 48 个原有容量字段，容量公式为 `F-C-MLA-BMM-1`。证据显示调用形状和按头跨度，stored_shape 只记录有效形状。没有新增存储或重复计费。

### 5.1 复现

在仓库根目录选择新目录。物化案使用配置名中的 materialized 替换 fused，并指定另一输出目录。

```bash
set -e
D=outputs/m2f09/example-mla-bmm
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_mla_bmm_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_mla_bmm{,_product}.py
```

完整矩阵沿用 [F09-G 第 6.1 节](M2_F09_EXPERT_WORKSPACE_REVIEW.md#61-复现)。输入为第 3 节正式清单和 v15 原始分析，配置前缀为 mla_bmm，产品输出根为 v16。兼容组增加 v15_fused 和 v15_materialized，使用原 mla_linear 配置。导出、浏览器和交付收据置于 mla-bmm/acceptance。备齐文件后执行以下核验。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v16/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_mla_bmm_product.py "$D" "$mode" "$name" \
      > "$D/v16/audit/$mode-$name.json"
  done
done
.venv/bin/python evals/m2/audit_f09_delivery.py "$D" --version v16 \
  > "$D/mla-bmm/acceptance/acceptance.json"
```

### 5.2 数据核验

16 个场景逐字段比对第 3 节独立清单和 v15，合计 1574704 行指标保持原值和状态。CSV 仅分析计划和根节点来源变化。每案保留 17033 条存储记录及相同的 327 个未引用 ID。1738 个收缩输出中，存储类型未知从 326 降至 278，计算、累加精度未知仍为 1324、1462。保留 partial 和 not_verified。未运行 GPU 推理，实际后端与完整峰值仍未知。

| 融合基准文件 | SHA-256 |
|---|---|
| analysis.json | `8298dd8639cfe2fc8d25834427937479e332db79e86a3a2ec50e05d49a207752` |
| nodes.csv | `88e0d8ce8dcbd71f3e1a797ee768e478d2db2110bf38f702b39785ee19822f90` |
| report.html | `d81b042514ba56f2f53285563b9d950affca9522bee84c314ea8bc0320dd593c` |

25 组旧配置的场景、JSON 和 CSV 与原件逐字节相同。两案基准重复生成、往返和重复导出一致。六份离线报告通过 Chromium 和 Firefox 功能与下载测试，两案基准在每种浏览器各核对 211 个详情样例，包括第 3、91、92 层的共享存储双向导航。汇总收据见 `outputs/m2f09/mla-bmm/acceptance/acceptance.json`。

<a id="53-待人工审阅"></a>

### 5.3 人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `d81b0425`）。以下保留原核验范围。

只审阅 `outputs/m2f09/mla-bmm/acceptance/fused/baseline/report.html`，历史长度 4096，单请求目标 20 token/s。旧报告的审阅状态独立保留。

1. 在记录检索中选择 Tensor，输入 `kimi3.decode.baseline.decode.layer.092.attention.q_absorb.out`。核对 BF16、存储形状 [96,512]、容量 98304 B，输入和输出头跨度分别为 384 B 和 1024 B。
2. 查看同层 v_expand.out，核对 [96,128]、预分配目标、不读 LSE。通过关联存储跳转 flatten.out，再反向跳回。两者共享 24576 B，flatten 的有效形状为 [1,12288]。
3. 对照第 3、91 层，核对以上约束相同。确认 pv 的 98496 B 写入包含独立的 192 B LSE，v_expand 读取 12681216 B，计算和累加精度仍显示未知。
