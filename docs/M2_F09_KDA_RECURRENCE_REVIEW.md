# M2-F09-K · KIMI 3 Decode 的 KDA 递推内部归约

2026-12-25，显式 v17 基线 `afee165`。**69 层的 138 个 state_matvec 结果均在融合内核中直接使用。** 逻辑计算精度已是 FP32。保留未知存储类型、存储形状、容量与累加精度，建议在节点详情解释原因。本批仅做独立核验，产品接入建议见第 4 节。

## 1. 固定路径

模型提交 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。沿用 [F07-D](M2_F07_ACTIVATION_SPEC.md) 与 [F09-F](M2_F09_REMAINING_REVIEW.md) 的单请求、单行、单步、单 rank、非投机、无恢复或重放、有效正 slot 和 BF16 卷积出口条件。模型配置 H=96，K=V=128，gate_lower_bound=-5。以下位置相对 `vllm/models/kimi_k3/nvidia/`。F 指 `ops/third_party/kda/fused_recurrent.py`。

| 固定源码 | 核验结论 |
|---|---|
| kda_metadata.py 327–358、445–458、627–635，kda.py 1310–1317、1501–1554 | 普通 Decode 没有分配给混合批的非投机切片，non_spec_out 为 None。卷积写 packed QKV，递推返回临时结果，随后复制到预分配 core |
| F 582–671 | 调用 fused_recurrent_kda_packed_decode_kernel。输出由 mixed_qkv.dtype 分配。BK=128，BV=32，grid=(4,96)。不沿用通用多 token 内核的 BV 调优表 |
| F 512–534 | 每个程序读取一个头的 32 行状态，覆盖全部 K。state_idx≤0 时写零并提前返回，不能套用下述正 slot 计费。S=0 只说明没有历史 token，不能推出 slot 编号为零 |
| F 535–568 | Q、K、V 读入后转 FP32。Q 与 K 按平方和加 1e-6 做归一化，Q 再乘 128 的负二分之一次方。启用带下界的门 |
| F 569–579 | 在衰减后、更新前做第一次归约。用误差和 beta 更新状态后做第二次归约。有效路径只有输出和状态两个写出目标 |

### 1.1 两次归约

记每个头的状态为 S[V,K]，d 为逐键衰减向量，k 为归一化键，q 为归一化且缩放后的查询。下表的求和均沿 K 轴进行。

| 逻辑步骤 | 表达式 | 下一步 |
|---|---|---|
| state_decay | D[v,j] = S[v,j] × d[j] | prediction 和 update 共用 |
| prediction | p[v] = Σⱼ D[v,j] × k[j] | 直接从输入值减去 p，形成 error |
| delta / update | u[v] = sigmoid(raw_beta) × (V输入[v] − p[v])，S′[v,j] = D[v,j] + u[v] × k[j] | readout 和同级 recurrent_write 共用 |
| readout | y[v] = Σⱼ S′[v,j] × q[j] | cast_back 转换后写入临时输出 |

两者逻辑形状均为 [1,1,96,128]。每次归约每层为 96 × 128 × 128 = 1572864 MAC，按 1 FMA = 2 FLOPs 得 3145728 FLOPs。69 层两组共 217055232 MAC、434110464 FLOPs。以上均为现有算术计数。

### 1.2 精度证据的范围

`kimi3_ops.py` 已对两处 state_matvec 设置 FP32 逻辑计算。固定的 PyTorch CI 参考 Triton 提交为 `675c59878aa2280b31f722aaf42b825fcee21de8`，收据见 `evals/m2/output_dependencies.json`。其 `python/triton/language/standard.py` 262–293 中，tl.sum 的默认类型选择不会为 FP32 输入插入转换，组合函数为加法，随后委托 core.reduce。两处调用均没有显式 dtype 参数。

可以展示“FP32 表达式沿 K 归约”。当前收据只覆盖参考版本的 Python 层，无法据此确认部署版本、实际归约指令或中间舍入。延续 v17 对这两种收缩算子的口径，accumulation_dtype 暂留未知。readout 的转换目标是 BF16，不能反推其归约过程为 BF16。内部归约没有独立写出，寄存器、片上暂存和溢出量均未知。

## 2. 单层存储与逻辑读写归属

相对于当前活动 slot 基址，每个程序的状态起点为 `(head × 128 + v_block × 32) × 128 × 4` B，跨度 16384 B。相对于临时输出基址，起点为 `(head × 128 + v_block × 32) × 2` B，跨度 64 B。384 个程序分别完整覆盖两块有效数据。下表只列本批关注的边界，省略门、卷积和 Norm 自身的费用。

| v17 归属 | 每层读 B | 每层写 B | 说明 |
|---|---:|---:|---|
| state_float | 6291460 | 0 | FP32 活动状态 6291456 B 加已有 INT32 索引 4 B |
| q_l2.cast、k_l2.cast、error | 各 24576 | 各 0 | BF16 的 Q、K、V 分别计一次 |
| prediction、readout | 各 0 | 各 0 | 没有独立边界访问，不能由此推断容量为 0 |
| recurrent_write | 0 | 6291456 | 与 recurrent.before 共享同一活动 slot。完整状态池未知 |
| cast_back | 小计 24576 | 小计 49152 | 写临时结果 24576 B，再复制到 core，复制读写各 24576 B |

cast_back、output_gated 与 flatten 仍共享原 IR 存储引用。逻辑引用不能消除实现中的临时输出，也不能将临时量重复归给 readout。保持既有 incomplete 小计。分块导致的潜在重复加载不累加进逻辑流量。未估算 HBM 访问或全局峰值。

## 3. 复现与结果

在仓库根目录保留 v17 原始产物、F09-F 清单及 F01 证据。输入摘要见 `evals/m2/f09k_v17_inputs.json`，输出使用新目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_kda_recurrence \
  --output-dir outputs/m2f09/kda-recurrence/recheck --jobs 4
.venv/bin/python -m pytest -q tests/test_f09_kda_recurrence.py
```

脚本复验来源和配置，在固定源码的语法树中检查正 slot 分支、归约顺序、更新和写出目标。逐层核对 v17 图、别名、计费、类型与 F09-F 遗留清单。融合和物化两案各 8 个场景共用同一组 138 行结果。正式目录为 `outputs/m2f09/kda-recurrence/verified/`。

| 文件 | SHA-256 |
|---|---|
| reductions.csv | `aa7cef95d6c7af3f863aba76e9a9eb4512cd9140b9f466e157abd8da6179a3ac` |
| tiles.csv | `c5b1c899768ef32875af7864a538bdff74c86da3aef375ac62ce14c0c323d664` |
| summary.json | `34fa28f8a79cbcb3e04d530f713a515baddd08a7524142a528e6087c2f76f04b` |

## 4. v18 接入建议（审阅通过）

2026-12-25，用户确认过往待审内容均通过。以下为审阅通过的接入方案，v18 尚未实施，后续报告单独验收。

| 决策 | 建议 |
|---|---|
| F09-K-D01 | 两案显式继承 v17，增加条件和公式版本。只接受固定 packed Decode、正 slot、FP32 递推状态、BF16 卷积出口，保留原计划及历史配置 |
| F09-K-D02 | 在 69 个 prediction 和 69 个 readout 的 Tensor 及关联存储详情中分别说明更新前预测和更新后读出。保留未知存储类型、存储形状和容量，不创建独立缓冲区 |
| F09-K-D03 | 保留 FP32 逻辑计算和未知累加精度，展示 tl.sum 输入与参考实现的证据边界。保持 1738 个收缩输出中存储、计算、累加类型未知分别为 254、1324、1462 |
| F09-K-D04 | 保留 state_float、recurrent_write 和 cast_back 的现有归属。保持原计费、别名、partial 和 not_verified，不叠加重复加载或临时峰值 |
| F09-K-D05 | 对账 16 个新场景、29 组历史配置，核验重复生成、往返和双浏览器下载。检查三处代表层的两个内部归约、状态写回和临时复制说明。融合基准单独人工审阅 |
