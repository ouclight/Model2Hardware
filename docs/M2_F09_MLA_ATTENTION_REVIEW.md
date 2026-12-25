# M2-F09-J · KIMI 3 Decode 的 MLA 注意力内部精度和物化边界

2026-12-25，显式 v16 基线 `478b68b`。**建议只给 24 个 PV 输出补 BF16 存储信息。24 个 QK 只记录融合条件和完整矩阵未独立写出的原因。** 本批核验没有修改产品。第 4 节为接入建议。

## 1. 路径与精度证据

沿用 [F09-I](M2_F09_MLA_BMM_REVIEW.md) 固定的 KIMI 3 快照 `c7945ea0e737dcaddd22c68ddb7639b1407c081c` 和 vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。限定单步、单行、单请求文本 Decode，TP=DCP=1，CUDA eager、NoPE、BF16 查询及缓存、TRITON_MLA、无滑窗。假设该路径成功返回。两案的 sigmoid 差异不改变注意力出口。逐文件摘要在 summary.json 的 sources 中。

下表路径相对 vLLM 仓库的 `vllm/`。T 指 `v1/attention/backends/mla/triton_mla.py`，K 指 `v1/attention/ops/triton_decode_attention.py`。

| 固定源码 | 结论 |
|---|---|
| models/kimi_k3/nvidia/mla.py 702–751、802–811 | q_absorb 与 64 维共享分量拼接。forward_mqa 返回 latent_out 和 LSE。DCP=1 跳过跨 rank 合并，只把 latent_out 交给 V 扩展 |
| T 286–326、358–378，K 742–846 | 输出 O 和 LSE 按查询 dtype 分开分配。缓存补一个 KV 头，前 512 维为 V，96 个查询头共享它，走 grouped 的两阶段实现 |
| K 325–479、499–584 | 每组 16 头、每块 32 个位置。QK 由 512 和 64 两个点积相加、缩放、掩码。共享分量在本路径不应用 RoPE。转置已加载的 512 维 K 得到 V |
| K 368–479 | 在线更新最大值、分母与加权和。局部指数权重在点积前转成 V 的 BF16 类型。每个非空分片写出局部归一化 O 和局部 LSE |
| T 307–321，K 591–702 | 分片中间缓冲区为 FP32。第二阶段按局部 LSE 重新加权并归一化，写入 BF16 目标 O 和 LSE。即便只有一个分片也保留两阶段 |

QK 的逻辑形状为 [1,1,96,N]，N 为历史长度加 1。源码没有分配完整分数矩阵，也没有向独立的全局 Tensor 写出归一化概率。分块中间值仍需片上资源，寄存器分配和溢出未知。逻辑 softmax.divide 不等同于内核中转为 BF16 的未归一化局部权重。

两阶段均有显式 FP32 累加缓冲。源码没有单独证明每个 tl.dot 在实际设备上的内部乘法和归约精度。保留 QK/PV 的 compute_dtype、accumulation_dtype 未知，在证据中区分输入类型、源码变量类型和最终存储类型。

## 2. 单层计费和工作区

| 逻辑节点 | MAC | 已计逻辑读 / 写 B | 独立有效载荷 |
|---|---:|---:|---|
| qk | 96 × N × 576 | 110592 / 0 | 完整分数矩阵独立写出 0 B，存储类型和存储形状留空 |
| pv | 96 × N × 512 | 0 / 98496 | O 为 [1,96,512] BF16，98304 B。另有 [1,96] BF16 LSE，192 B |
| v_expand | 96 × 512 × 128 | 12681216 / 24576 | 读取 O 与权重，排除 LSE，沿用 F09-I |

每个 MAC 对应 2 FLOPs。PV 的逻辑形状仍为 [1,1,96,512]。24 层 O 的有效载荷算术和为 2359296 B，不能用作峰值或新增流量。cache_read 维持原已知小计 `1152 × N + 4 × ceil(N/5760) + 4` B，保留 incomplete。内部节点已有零读写只适用于融合调用边界。未追加分块重复加载、清零或工作区费用。

沿用 [F03-B 第 6.2 节](M2_F03_MLA_SPEC.md#62-工作区的三个不同量) 及 [F07-E 第 9.3 节](M2_F07_ACTIVATION_SPEC.md#93-工作区与使用区间)。无滑窗且非 batch-invariant 时，分片数 K 为 `min(next_power_of_2(max(1,M//512)),2×SM数)`，M 为 metadata.max_seq_len，可大于 N。batch-invariant 时 K 固定为 1。每个分片占 96 × 513 × 4 = 196992 B。申请量按 K 计，第一阶段写和第二阶段读分别按非空分片数 `ceil(N/ceil(N/K))` 计。

- 分片示例仅为复算，取 M=N、8 个 SM 使所列场景不触发截断，未选定器件。N=4097 时 8 片，每片至多 513 个位置，每头累计 135 个块，Mid_O 申请 1575936 B，读写各 1575936 B。
- 若 N=1、M=4097、8 个 SM，仍申请 8 片，只有 1 片参与读写。不能用历史长度单独推断实际工作区，更不能乘 24 推断全局峰值。

## 3. 独立核验与复现

在仓库根目录保留 F09-I 的 v16 原始矩阵、F09-F 剩余输出清单及前序固定来源。输出目录必须为新目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_mla_attention \
  --output-dir outputs/m2f09/mla-attention/recheck --jobs 4
.venv/bin/python -m pytest -q tests/test_f09_mla_attention.py
```

输入摘要见 `evals/m2/f09j_v16_inputs.json`。两案各 8 个场景，逐层校验 13 个节点的依赖、逻辑形状、已有读写与输出归属。两案的同场景记录一致，attention.csv 按场景保留一份，共 384 行。两案基准只在内存中试填 PV 存储类型、形状与容量，均通过 WorkloadIR 校验。存储记录仍为 17033 条，原图有 327 个未引用 ID。分片样例与 F07 复算一致。小尺寸归约测试仅验证数学关系，未进行 GPU 实测。

两次生成逐字节相同，正式目录为 `outputs/m2f09/mla-attention/verified/`。

| 文件 | SHA-256 |
|---|---|
| attention.csv | `9c1cb8616129c7cf736f9fcecd3564fe23f4e13ad4ac42aef29eac174667f27c` |
| split_examples.csv | `995d08991a146c12d415d14676857571899bc5890859f01365c31ccef9006342` |
| summary.json | `7e99b59bcc3a7f53bc45de18a12542f566fddbfccf4ae8e892ba7cfaed631fac` |

## 4. v17 接入建议（待确认）

| 决策 | 建议 |
|---|---|
| F09-J-D01 | 两案显式继承 v16，增加条件和公式版本。绑定固定源码、单行 CUDA grouped TRITON_MLA、TP=DCP=1、无滑窗与 BF16 输入。前提不符时拒绝套用 |
| F09-J-D02 | 只为 24 个 pv.out 填 BF16、stored_shape [1,96,512] 和原 storage 的 98304 B 有效容量。独立 LSE 沿用原写入归属，不创建虚构语义 Tensor |
| F09-J-D03 | 24 个 qk.out 保留逻辑形状、未知存储类型、未知存储形状及未知容量。用原因和证据说明没有完整矩阵独立写出，避免把内部开销标成零。QK/PV 的计算和累加字段保持未知 |
| F09-J-D04 | 不新增读写、驻留、工作区或峰值。保持 1738 个收缩输出的统计分母，预计存储类型未知从 278 降至 254，其中含 24 个未独立物化的 QK。计算与累加未知仍为 1324、1462。保留 partial 和 not_verified |
| F09-J-D05 | 16 个场景全字段对账，27 组历史配置兼容。验证分片与页边界、LSE 分离、QK 说明、PV 容量、往返和双浏览器下载。融合基准单独人工审阅 |
