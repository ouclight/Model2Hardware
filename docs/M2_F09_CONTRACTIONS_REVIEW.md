# M2-F09-D · KIMI 3 Decode 收缩算子精度审阅

2026-12-25，产品基线 `7ad75d0`，显式 v10。**建议先补齐 MoE 合并前 184 个投影输出的条件存储信息。** 两路在普通 eager 路径下都产生独立的 BF16 结果，计算和累加类型仍待核实。本次只做静态分析，产品与离线图保持原样。第 4 节待确认。

## 1. 还有哪些精度未知

按 `F-C-CONTRACT-1` 选取节点，再与算子种类独立核对。两种 MLA 门控模式各 8 个场景的节点及三种精度完全一致。下表列出一个单步 Decode 图的数量，未知列之间有重叠。

| 收缩类型 | 节点 | 存储未知 | 计算未知 | 累加未知 |
|---|---:|---:|---:|---:|
| 普通矩阵乘 matmul | 1228 | 859 | 1228 | 1228 |
| MLA 批量矩阵乘 batched_matmul | 96 | 96 | 96 | 96 |
| 选中专家矩阵乘 expert_batched_matmul | 276 | 276 | 0 | 0 |
| KDA 状态矩阵向量乘 state_matvec | 138 | 138 | 0 | 138 |
| 合计 | **1738** | **1369** | **1324** | **1462** |

按模块和算子位置细分共 32 类。KDA 与 MLA 同名投影分开统计。例如 KDA 的 69 个 g_proj 已有 BF16 存储类型，MLA 的 24 个 g_proj 仍为空。专家的 276 个输出已有 BF16 计算和 FP32 累加证据，不能据此推断存在 276 份独立缓冲区。

## 2. 合并前的两路投影

固定 KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。沿用 v10 的 F01 普通 BF16 eager、单请求单 token、单分片、Marlin Standard、非 MegaMoE、无额外覆盖条件。第 0 层为 dense，以下针对第 1～92 层。

| 每层 | 路由分支 routed_up_proj | 共享分支 shared.down_proj |
|---|---:|---:|
| 输入来源 | routed_norm.affine | shared.situ.cast_back |
| 输入存储形状，条件推导 | [1, 3584] | [1, 6144] |
| 权重头部与运行权重形状 | [7168, 3584] | [7168, 6144] |
| 单次 MAC | 25,690,112 | 44,040,192 |
| 单次 FLOPs | 51,380,224 | 88,080,384 |
| 已有逻辑读小计 B | 51,387,392 | 88,092,672 |
| 已有逻辑写小计 B | 14,336 | 14,336 |

- **路由分支**。固定 `vllm/models/kimi_k3/nvidia/model.py` 第 310～341、480～510 行使用 ReplicatedLinear。普通 runner 在合并前执行 Norm 和升维，未传 residual。排除原地 addmm_。C11 的 K3 配置规范化将对应量化方式解析为 mxfp4，普通 Linear 使用未量化路径。
- **共享分支**。同文件第 252～305、451～473 行使用无 bias 的 RowParallelLinear。共享模块显式 reduce_results=false，单分片无序列并行，不走 GEMM-RS/AR。权重符合 ignore 条件。输入宽度 6144 来自两个共享专家各 3072 维。
- **共同边界**。逐层检查固定权重头部、运行布局、F01 生产端类型链与合并边。两种形状均不命中固定 skinny GEMM 表。普通 CUDA auto、非 batch-invariant、无 autocast、编译替换、子类或自定义分派，且调用成功时，原生二维无 bias 的 F.linear 走 matmul → mm。两份输出各为独立 BF16 [1, 7168]，保留逻辑形状 [1, 1, 7168]。不从写入字节或消费者反推精度。

每路已有读小计为 2 × K × 7168 + 2 × K B，覆盖权重与输入。两路输出分别写一次，合并节点已读 28672 B。每步 184 个输出共写 2637824 B，新增读写为 0 B。两份输入加合并结果局部共 43008 B，全图临时峰值仍未知。三份激活均不计入常驻容量。

## 3. CUDA 库调用能证明什么

PyTorch 2.14.0 固定提交 `2b3ec34829036a65cd9d1398ea72a0167dc37470`，以下文件均在 `aten/src/ATen/` 下。

1. `native/Linear.cpp` 第 132 行与 `native/LinearAlgebra.cpp` 第 202、2025 行说明原生二维 mm 的输出沿用输入选项。F01 已有此证据。此次补查 CUDA 端。
2. `native/cuda/Blas.cpp` 第 785～787 行的 mm 传入 beta=0、alpha=1，result 与 self 相同。第 187 行的直接 Lt 路径要求 beta=1，且第 259 行排除同一 result/self 进入独立 C、D 路径。第 604～620 行走普通 BF16 GEMM。底层仍可能按后端偏好使用 cuBLASLt。
3. 在 NVIDIA CUDA、未启用 TunableOp 的条件下，`cuda/CUDABlas.cpp` 第 1465～1471、1306～1317、1196～1202 行给出分派和 Lt 失败回退。第 1125～1173 行的 cuBLAS 分支传入 BF16 两个操作数、BF16 结果和 CUDA_R_32F 计算参数。Lt 分支经第 255～315 行及 `cuda/detail/CublasLtUtils.h` 第 295～341 行，类型映射为同样的 BF16 输入输出和 CUBLAS_COMPUTE_32F 计算参数。
4. `allowBF16ReductionCuBLAS()` 控制降低归约精度的许可和 Split-K 限制。经典分支有不支持的选项，Lt 使用归约方案掩码。v10 没有固定这些选项、最终算法或实际指令。**FP32 库请求不能直接填入 compute_dtype 或 accumulation_dtype。** 不推断具体部署后端、执行成功或实测带宽。

## 4. 待确认的产品接入建议

| 决策 | 建议 |
|---|---|
| F09-D-D01 | 以显式 v11 两案继承 v10，固定来源及普通线性路径前提，校验两路形状、F01 类型链和图边。缺条件时拒绝套用，旧版保持兼容。 |
| F09-D-D02 | 仅为 92 对投影输出补 storage_dtype=BF16、stored_shape=[1, 7168] 和每份 14336 B 有效激活容量。保留三维逻辑形状，不给输入、内部视图或工作区补值。 |
| F09-D-D03 | 计算和累加字段仍未知。将 BLAS 接口条件写入证据说明，明确区分 BF16 操作数、FP32 库请求与内部归约。 |
| F09-D-D04 | 使用原有独立 storage，核对两次写与合并读取的唯一归属。MAC、FLOPs、常驻、读写小计、未知项及全局峰值不变。仅存储未知数预计由 1369 降至 1185。 |
| F09-D-D05 | 验收 16 组新场景和 15 组旧版，逐字段比较、重复生成、往返和双浏览器离线验证，单独提交新的融合基准图审。 |

## 5. 复核与交付范围

需要固定来源、F01 的 `outputs/m2f01/table/verified/chain.json` 及 F09-C 的 16 份 v10 原始 JSON。在 Model2Hardware 根目录执行，输出目录须为新目录。

```bash
.venv/bin/python -m evals.m2.audit_f09_contractions --output-dir outputs/m2f09/contractions/check
.venv/bin/python -m pytest -q tests/test_f09_contractions.py tests/test_source_bundle.py
```

输入哈希见 `evals/m2/f09d_v10_inputs.json`，三份 CUDA 静态源码及同提交 LICENSE 见 `evals/m2/torch_cuda_mm_sources.json`。正式产物在 `outputs/m2f09/contractions/verified/`。summary.json 记录来源、条件和汇总，contractions.csv 逐节点列出现状，families.csv 按 32 类归并，projections.csv 列出 184 个候选输出及既有费用。

本轮审阅仅针对第 4 节设计选择。未修改 v10、未生成新 HTML、未执行 GPU 推理，M2 保持开放。
