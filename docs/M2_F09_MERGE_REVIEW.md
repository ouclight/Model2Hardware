# M2-F09-C · KIMI 3 Decode 的 MoE 合并出口审阅

2026-12-25。**建议在新配置中补齐 92 个合并结果的 BF16 存储类型、二维存储形状和单份有效载荷，沿用现有读写计费。** 本次完成独立静态核验，第 4 节待确认。现有 v9 数据、HTML 和人工审阅状态不变。

## 1. 每个出口存什么

第 0 层为 dense。第 1～92 层各有一个 `ffn.merge`，把路由专家升维投影和共享专家下投影的结果相加。以单请求单步 Decode 为例，两份输入各含 7168 个 BF16 元素。普通 eager 加法产生一份独立结果，返回时的切片和 view 共用它。

| 项目 | 单层结论 | 含义 |
|---|---:|---|
| 逻辑形状 | [1, 1, 7168] | 保留批次、当前 token 和隐藏维 |
| 条件存储形状 | [1, 7168] | 将有效 token 展平，宽度不变 |
| 合并输出有效载荷 | 14,336 B | 7168 × 2 B，只计一份激活 |
| 两输入和输出同时存在 | 43,008 B | 局部三行数据，不含其他存活对象和分配器开销 |
| 数学计算 | 7,168 FLOPs，0 MAC | 逐元素加，内部计算和累加类型仍未核定 |
| 已有逻辑读 / 写小计 | 28,672 / 14,336 B | 两份输入各读一次，结果写一次 |
| 后继读取 delta | 14,336 B | 已包含在下一次 AttnRes 的读小计中 |

每步 92 个合并节点合计已计读 2,637,824 B、写 1,318,912 B。新证据带来的**增量读写为 0 B**。这些数值不能推导实测 HBM 访问量。激活不计入常驻容量，不能把所有层的输出相加作为全图临时峰值。

## 2. 条件与来源

固定 KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，PyTorch 2.14.0 `2b3ec34829036a65cd9d1398ea72a0167dc37470`。以下为源码静态推导，未在 GPU 上执行。

1. 显式 v9 的两种 MLA 门控配置均继承 F01 的 `k3_f01_eager_marlin_v1` 条件。要求普通 BF16 loader、CUDA SM100、eager、单分片、无 EP/SP、无 autocast 或额外覆盖、非 MegaMoE、Marlin W4A16 与 NoDPEP Standard 正常 finalize。其余前提沿用 F01 第四批及 `conv_proof.verify_producers`。逐层核对 13 个生产位置，合并前两路均为 BF16。F01 历史表仍为未选案例，未从消费者指针反推生产精度。
2. vLLM 的 `vllm/models/kimi_k3/nvidia/model.py` 第 652～688 行给出 token 展平、共享分支输入和返回 view。同目录 `latent_moe_runner.py` 第 170～186、300～315 行的融合路径要求 TP 大于 1，本例走父类。排除融合路径的原地 add_ 和 MegaMoE 的 addmm_。
3. `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` 第 490～525、551～595、780～812 行显示普通路径使用 `shared_output + fused_output`。本例无额外归约或零专家修正，返回宽度由共享输入确定，切片保留完整 7168 列。
4. PyTorch 的 `aten/src/ATen/native/native_functions.yaml` 第 542～570、5520、8183 行区分函数式 add、原地 add_ 和别名视图。`native/BinaryOps.cpp` 第 151～156 行及 `TensorIterator.cpp` 第 400～480、570～596、947～971、1325～1372 行说明同设备同类型的两个 BF16 非标量输入沿用共同类型创建输出。`native/TensorShape.cpp` 的 slice 和 view 实现保持存储别名。该证据只约束输出存储，不证明加法内部精度，也不适用于编译融合、延迟 finalize 或其他后端。

## 3. 跨层与独立对账

语义路径保留 `ffn.merge → residual.add → 下一次 AttnRes.sources`。运行时对 delta 的读取由该 AttnRes 的 `cast_back` 统一归属。第 1～91 层连接下一层 pre_attention，第 92 层连接 final_attnres。不得在 residual.add 再记一遍，也不把它的未知访问写成零。

对第 i 个 MoE 层，行宽 R = 14336 B，后继已计的读小计为 (ceil((i+1)/12) + 2) × R，写小计通常为 2R。i 取 11、23、35、47、59、71、83 时保存块，写为 3R。最终一次读 143360 B、写 28672 B。F07 四组历史 MoE 与 AttnRes 台账逐对验证这 368 组关系。每对沿用相同的历史输入，仅比较约定不变的节点、归属和费用，未将历史 Artifact 当作 v9。

v9 两案各跑 S=0、4096、5758～5761、8192 的 20 token/s，以及 S=4096 的 40 token/s。16 × 92 个出口的图边、storage 唯一性、现有未知字段与计费一致，故共同导出一张 92 行表。两次生成逐字节一致。额外注入重复写、遗漏 delta、错误存储 ID 和末层错接，独立对账均拒绝。

## 4. 待确认的产品接入建议

| 决策 | 建议 |
|---|---|
| F09-C-D01 | 使用显式 v10 两案和新公式版本，继承 v9 条件，核验固定源码、13 个生产位置、分支和图边。条件不符拒绝套用，旧版不迁移。 |
| F09-C-D02 | 只对 92 个 `ffn.merge.out` 补 BF16 和存储形状 [1, 7168]，保留逻辑三维形状。独立标注条件来源，计算与累加类型保持未知。 |
| F09-C-D03 | 在现有 activation storage 上记录单份有效容量 14336 B，切片和 view 不另建副本。两路投影字段单独核验，不扩为分配器容量或全图峰值。 |
| F09-C-D04 | 保持已有 MAC、FLOPs、特殊操作、常驻和访问指标及完整性状态。逐层检查消费归属，保留 partial、not_verified 及全图峰值未知。 |
| F09-C-D05 | 接入后核对两案 16 组全字段差异、13 组旧版兼容、重复生成、JSON 往返及离线报告。新报告单独图审，不继承旧版签核。 |

## 5. 复核入口

在 Model2Hardware 仓库根目录执行。需要 F01 第四批 chain.json、F07 的 moe 和 attnres 两份四场景台账及 F09-B 第 6 节的 v9 原始输入。输出须使用新目录。

```bash
set -e
D=outputs/m2f09/merge
.venv/bin/python evals/m2/audit_f09_merge.py --output-dir "$D/check"
.venv/bin/python evals/m2/audit_f09_merge_matrix.py "$D/check"
.venv/bin/python -m pytest -q tests/test_f09_merge.py tests/test_source_bundle.py
```

固定输入摘要见 `evals/m2/f09c_v9_inputs.json`，PyTorch 四份源码与同版本 LICENSE 见 `evals/m2/torch_merge_sources.json`。正式结果在 `outputs/m2f09/merge/verified/`。

| 文件 | SHA-256 |
|---|---|
| merge.json | `7de42cf05df5f8214f1c4183f18490d82314ee554d5e0c5fe8c4e51fa8067203` |
| layers.csv | `cc5e294b379bfb97bb0b6e75991e788ad2a5651120c0672d6b97cc10558542bb` |
