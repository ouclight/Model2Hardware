# M2-F09-E · KIMI 3 Decode 剩余 FFN 投影审阅

2026-12-25，产品基线 `85fda37`，显式 v11。**建议保留 279 个逻辑输出，用 186 份激活存储表征它们。** 每对 Gate/Up 共用一个缓冲区，两个算子仍分别展示。第 4 节的五项建议已由用户整组采纳。第 1～5 节记录接入前的静态核验，第 6 节记录 v12 实施和独立图审范围。

## 1. 逐层结果

固定单请求、单 token、未分片文本 Decode。沿用 v11 普通 CUDA eager、无 autocast 或编译覆盖、非 MegaMoE、线性调用成功及 F01 的完整条件。下表均为条件 BF16 存储结果。

| 位置 | 逻辑输出数 | 每个逻辑输出的存储形状 | 每份底层缓冲区形状 | 份数 | 每份有效字节 |
|---|---:|---|---|---:|---:|
| 第 0 层 Dense Gate/Up | 2 | [1, 33792] | [1, 67584] | 1 | 135168 |
| 第 0 层 Dense Down | 1 | [1, 7168] | [1, 7168] | 1 | 14336 |
| 第 1～92 层共享专家 Gate/Up | 184 | [1, 6144] | [1, 12288] | 92 | 24576 |
| 第 1～92 层路由降维 | 92 | [1, 3584] | [1, 3584] | 92 | 7168 |

以第 1 层为例，Gate 占字节区间 [0, 12288)，Up 占 [12288, 24576)。第 0 层对应 [0, 67584) 和 [67584, 135168)。两个区间首尾相接，内容不同。两段是逻辑视图，运行时无需分别创建两个 Tensor 对象。SiTU 另写自己的输出。

每步上述投影的已计逻辑写小计为 135168 + 14336 + 92 × (24576 + 7168) = **3069952 B**。这是跨层累计写入，不能用作同时存活的临时峰值或实际 HBM 流量。共享一份存储也不减少两个逻辑矩阵乘的 MAC 和 FLOPs。

## 2. 证据链

固定 KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，PyTorch 2.14.0 `2b3ec34829036a65cd9d1398ea72a0167dc37470`。vLLM 路径相对该版本仓库根目录。

1. **合并生产**。`vllm/models/kimi_k3/nvidia/model.py` 第 244～261、298～304、451～473 行以两个等宽分区构造 MergedColumnParallelLinear，一次投影后把完整结果交给 SiTU。第 1352～1353 行将 Gate、Up 分别映射为分片 0、1。`vllm/model_executor/layers/linear.py` 第 619～635、745～806、880～885 行给出总宽度、分区和前向调用。固定配置下共享宽度为 2 × 3072。
2. **消费次序**。`vllm/model_executor/layers/activation.py` 第 193～201 行按输入末维的一半分配同类型输出。`csrc/torch_bindings.cpp` 第 699、956 行绑定普通 situ_and_mul。`csrc/activation_kernels.cu` 第 500～516、1041～1060 行将每行首地址用作 Gate，向后移动 d 个元素读取 Up，写入独立的 d 元素输出。未使用 masked 或量化分支。这里的 float 转换是 SiTU 内部操作，不能推断上游 GEMM 累加类型。
3. **独立输出**。第 0 层的 RowParallelLinear 接受 SiTU 结果，生成供下一次 AttnRes 使用的 delta。第 1～92 层的 ReplicatedLinear 在 model.py 第 480～488、634～659 行对原隐藏行降维，允许与路由器并行。16 个专家槽位共享这一行输入，不能按槽位复制计费。
4. **精度**。逐层核对固定权重头部、F01 类型链、量化配置规范化和运行布局。以真实投影权重形状 [67584, 7168]、[7168, 33792]、[12288, 7168]、[3584, 7168] 核对 skinny 计划，均未命中。沿用 F09-D 的二维无偏置 F.linear → mm 条件结论。BF16 输出、FP32 库请求与实际乘法和归约类型分别记录。未执行 GPU 推理。

## 3. 存储和计费如何对应

v11 已经将 Gate 和 Up 的权重绑定到同一份权重存储。两份输出仍各引用一个容量未知的 activation storage。接入时只调整激活归属，保持权重、算子 ID、Tensor ID 和逻辑形状不变。

- Gate 节点已承担一次隐藏行读取和整行写入。Up 节点已有独立的权重切片读取，写入字段维持 unknown，不能再加一份切片写入，也不能把未知直接改成零。SiTU 的 cast_back 已承担整行读取。
- 路由降维输出每层已写 7168 B，选中专家 gate_proj 的激活读小计已含这 7168 B。第 0 层 Down 已写 14336 B，第 1 层 pre_attention.cast_back 读小计 43008 B 包含该 delta。不得再向 dispatch 或 residual.add 收取同一笔费用。
- 对两案基准各做一次内存中的存储 ID 替换试验。每对移除两个旧占位，增加一个共同 ID。存储记录由 17683 降至 17590，原有 327 个未引用记录集合不变。两案均通过 WorkloadIR 结构和图校验。此试验只验证引用关系，不证明全图生命周期或分配器复用。

## 4. 已采纳的产品接入决策

| 决策 | 建议 |
|---|---|
| F09-E-D01 | 使用显式 v12 两案继承 v11 和新公式版本，校验固定权重、普通线性路径、F01 类型链、SiTU 绑定和切片次序。缺条件拒绝套用，旧版保持兼容。 |
| F09-E-D02 | 为 279 个逻辑输出记录条件 BF16 和各自二维 stored_shape，保留三维逻辑形状。计算与累加字段继续未知。预计收缩输出的存储未知由 1185 降至 906，计算与累加未知仍为 1324、1462。 |
| F09-E-D03 | 93 对 Gate/Up 各共用同层的 gate_up_proj.out.storage，删除替换后的空占位。每个 Tensor 的证据写明所属半区、字节范围和整行容量，保持现有 schema。另 93 个独立投影沿用原 storage ID。 |
| F09-E-D04 | 仅记录有效激活载荷，维持原有算术、权重、常驻、访问小计及状态。逐对检查分区无重叠、无空洞，完整写入只归 Gate。保留 partial、not_verified 和峰值未知。 |
| F09-E-D05 | 对账新配置 16 组、旧版 17 组。验证共用 ID、旧占位消除、双向导航、全字段差异、重复生成、往返与双浏览器离线报告。新融合基准单独图审。 |

## 5. 复核入口

在 Model2Hardware 根目录运行。需要 F01 第四批 chain.json 和 F09-D 第 6 节的 16 份 v11 原始分析。输出使用新目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_ffn --output-dir outputs/m2f09/ffn/check
.venv/bin/python -m pytest -q tests/test_f09_ffn.py tests/test_source_bundle.py
```

来源收据为 `evals/m2/ffn_situ_sources.json`，输入摘要为 `evals/m2/f09e_v11_inputs.json`。两案各 8 个场景均得到相同的 279 行输出和 186 行存储清单。正式记录在 `outputs/m2f09/ffn/verified/`。

| 文件 | SHA-256 |
|---|---|
| outputs.csv | `7fd17c5313d2e9a39a4c47583dca53d35e07802dad5918a41d2048e9caa979d9` |
| buffers.csv | `6f55460bc7d5647502d760cdbc371626a5253d72ede544515b81e3f200566703` |
| summary.json | `c16d1825231dd9b89666190051ead5ace94477c6a1e5ca63dd5443c342eb8f74` |

## 6. v12 接入与验收

仅显式选择 `kimi3_runtime_ffn_fused.json` 或 `kimi3_runtime_ffn_materialized.json` 时启用 `k3_eager_bf16_situ_v1`，公式版本为 `m2-resource-24-ffn-storage`。两案沿用 v11 的 MLA sigmoid 差异。复用 F01 逐层条件链，校验固定来源、SiTU 参数、物理投影形状、权重头部、生产者与消费者以及已有计费。任一前提不满足则拒绝生成该案。

`F-C-FFN-1` 仅给出每份激活的有效载荷。对宽度 d 的两个 BF16 切片，整行 4d B，前后半区依次为 [0, 2d) 和 [2d, 4d)。单独下投影宽度 n 对应 2n B。保留三维逻辑形状和二维存储形状。Gate 记整行写，Up 保留权重切片读取与未知写状态。每步已有写小计 3069952 B，新增计费 0 B。计算与累加类型、实际 HBM 流量和全图峰值均不能由载荷推得。

### 6.1 复现

在仓库根目录运行。使用新目录并保留第 5 节的 v11 输入与独立审计结果。

```bash
set -e
D=outputs/m2f09/example-ffn
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_ffn_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_ffn_product.py tests/test_f09_ffn.py
```

完整矩阵沿用 [F09-D 第 6.2 节](M2_F09_CONTRACTIONS_REVIEW.md#62-复现)，配置前缀换为 ffn，新输出目录为 v12，兼容组追加 v11_fused 和 v11_materialized 两份 projection 基准。两案各保留重复构建和往返。六份离线报告、两份重复导出、浏览器与交付收据放入 ffn/acceptance。完成构建、导出与浏览器核验后执行以下命令。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v12/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_ffn_product.py "$D" "$mode" "$name" \
      > "$D/v12/audit/$mode-$name.json"
  done
done
.venv/bin/python evals/m2/audit_f09_delivery.py "$D" --version v12 \
  > "$D/ffn/acceptance/acceptance.json"
```

### 6.2 结果与边界

16 个场景共 1574704 行指标，按独立清单从 v11 还原预期结果，逐字段对账通过。CSV 仅分析计划及根节点来源改变。17 组旧版场景、分析 JSON 和节点 CSV 字节一致。两案基准重复构建、往返和重复导出一致。每组 18392 个节点，存储记录从 17683 减至 17590，未引用记录仍为 327。1738 个收缩输出的存储、计算和累加类型未知数分别为 906、1324、1462。保留 partial 和 not_verified。

六份报告通过 Chromium 和 Firefox 离线数据与下载验证。每个基准每种浏览器核验 121 个详情样例，另检查三层 Gate → 存储 → Up → 存储 → Gate 导航。融合基准摘要如下。

| 文件 | SHA-256 |
|---|---|
| analysis.json | `7a84b8aa987b5fff1b56cfbadda400b2005d0fdac2823a80899e158c476182f5` |
| nodes.csv | `1fb86de2221d8a8f02d8bd0621d3d867befbdad325f2129a92e4a5989ad8e438` |
| report.html | `ba824de58cfea36f47c9346a3425d02a6cafd70de6e391ef4e01cf4f5f70a50d` |

<a id="63-人工审阅"></a>

### 6.3 人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `ba824de5`）。以下保留原核验范围。

本批仅审阅 `outputs/m2f09/ffn/acceptance/fused/baseline/report.html`，S=4096、20 token/s。旧报告的审阅状态独立保留。

1. 在记录检索选择 Tensor，输入 `kimi3.decode.baseline.decode.layer.092.ffn.shared.gate_proj.out`。确认三维逻辑形状、二维 BF16 存储形状、计算和累加未知。
2. 点击关联的 gate_up_proj.out.storage，核对 24576 B 与两个别名。跳转 Up，检查后半区 [12288, 24576) B，返回 Gate 检查前半区。第 0 层去掉 shared，整行应为 135168 B。
3. 对照第 92 层 routed_down_proj.out 的独立存储 7168 B，检查整行写入只归 Gate，Up 未知写未被显示为零。
