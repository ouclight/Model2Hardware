# M2-F04 · Norm、路由与输出语义

首批 F04-A 独立核验固定 KIMI 3 文本单步 Decode 的 KDA 输出门控 RMSNorm。输入采用 F03 的显式 v3 Artifact，沿用 B=1、TP=1、无投机、Triton KDA 递推条件。CustomOp 的实际分派仍未知。开发审计不改产品公式、schema、CLI、UI 或已有报告。

## 1. 分批范围

- A 核验 69 个 KDA 输出 Norm 的 eps、输入、权重、门控顺序、结果类型和写回条件。逐层对照现有图，以独立小例验证数学语义。其余 Norm 分别沿用各自来源，禁止将本次 eps 扩散到 Q/K L2、AttnRes、latent 或最终 Norm。
- B 接续已核验的 GroupedTopKRouter，核验加偏置选择与原分数取权、归一化、比例、并列及下溢行为。对具体实现和未规定顺序分开给出可验证范围。
- C 核验最终 Norm、LM head、logits 转型、后处理与 greedy argmax 的顺序、类型及并列边界。保留运行时选项与默认场景的区别。
- 后续产品接入前明确适用计划、公式版本、旧结果兼容及访问唯一归属，独立对账并按变更范围验收。A、B、C 已完成独立核验。[产品接入规格](M2_F04_INTEGRATION_SPEC.md)已采纳，显式 v4 已接入 I02 门控 Norm、I03 融合单组路由和 I04 输出链，不关闭 Q04 或 M2。

## 2. F04-A 核验口径

固定 vLLM 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，以其仓库内的实现为准。只读核验源码，不导入或执行上游代码。

1. `vllm/models/kimi_k3/nvidia/kda.py` 第 68、879、976～989、1552～1554 行从 FLA 的 ops/kda.py 导入并实例化类，显式传 sigmoid，未传 eps。当前选择的 Triton 递推结束后，调用 o_norm 并 copy_ 到 core_attn_out。其他提前返回的融合分支不在本批。
2. `vllm/third_party/flash_linear_attention/ops/kda.py` 第 457～527 行构造器默认 eps=1e-5、启用仿射权重、无 bias。native 直接使用 self.eps。forward_cuda 显式传 eps=self.eps，覆盖第 416 行 helper 的 1e-6。第 317～449 行传递同一 eps，D=128 进入 D≤512 分支。第 181～238 行实现 RMS 和 sigmoid 门控。
3. 对每头独立计算 `y_i = x_i / sqrt(sum_j(x_j²)/128 + 1e-5) × w_i × sigmoid(g_i)`。无减均值、残差或 prenorm。x 的运行形状 [1,1,96,128]，g 为 [1,96,128]，IR 显式保留请求和步维，w 为跨头共享的 [128]。x、g、w 转 FP32 计算，结果写为 x 的类型。数学参考使用 Python 浮点，覆盖零、近零、符号、非均匀权重和极端有限门值，不宣称与设备逐位一致。
4. native 急切路径产生结果再 copy_，编译融合未知。Triton 对连续 x 复用输入，g 按行步长索引，rstd 辅助数组按每头一个 FP32 值写出。若 contiguous 产生新缓冲则不可套用自拷贝结论。每步边界按元素列示，输入输出别名不免除结果写入。权重头部字节不推为运行时容量，内部临时量不加到产品或 HBM。
5. 校验场景、来源、全部 69 个头部、IR 子树和消费者，缺层、形状错配、错误算子、缺边或额外消费者均拒绝。旧 v3 的 epsilon 仍为 unsupported，本批识别证据缺口，不将其当作已经完成产品接入。

## 3. 复现与核验结果

从仓库根目录运行。输入也可使用[开发文档](DEVELOPMENT.md#f03-c3-显式-triton-mla-配置)生成的 v3 基准 JSON，S=4096，目标 20 Token/s。输出使用新目录。

```bash
.venv/bin/python -m model2hardware.linear_path_sources --gated-norm
D=outputs/m2f04/gated_norm/replay
.venv/bin/python scripts/audit_kimi3_gated_norm.py outputs/m2f03/integration/acceptance/baseline/analysis.json --output "$D/norm.json" --csv "$D/norm.csv"
.venv/bin/python -m pytest -q tests/test_gated_norm_analysis.py tests/test_source_bundle.py
```

2026-12-23 在固定模型 `c7945ea0e737dcaddd22c68ddb7639b1407c081c` 上逐层通过。69 个 o_norm.weight 头部均为 F32 [128]，每份 512 B。每层 x、g、输出各含 12288 个元素，权重 128 个元素。Triton 条件下还写出 96 个 FP32 rstd。头部类型不能证明加载后的权重类型。结果中的空 runtime_weight_dtype 和 selected_provider 表示尚未核定，空值不计作零。x=0.001、g=0、w=2 的单元素小例应得到 1/√11，能区分两个 eps 默认值。

正式目录 `outputs/m2f04/gated_norm/verified/`。审计 JSON 和逐层 CSV 的 69 行一致，独立重复生成的两个文件各自字节一致。

| 文件 | SHA-256 |
| --- | --- |
| norm.json | `277a43302b5fe3cbb146fa916e4c6bb45ed00f952fe3b2f3b882c28c83be5217` |
| norm.csv | `ef530f8ec0f92fdcdf5d96eed1005c7cf2b6807765a3f4267440ec4f78ee7ccb` |

## 4. F04-B 单组路由核验口径

限定第 1～92 层（零基）普通非 MegaMoE、非 monolithic、无路由替换或模拟、无 EPLB 重映射、单个有效 token 的 CUDA 条件分支。复用 C16/C17 的模型参数及枚举判据。不能将当前静态配置视为已经选择专家实现。逐层检查 896 个专家中选 16、1 组保留 1 组、sigmoid、归一化和比例 1.0，以及 gate.weight 和 correction bias 头部。旧 IR 的 1e-20 来自官方参考，运行时边界仍保留 unsupported。

- K3 nvidia/model.py 第 440～450、550～578、617～634 行，fused_moe/layer.py 第 138、321～329、466～471 行，runner/moe_runner.py 第 632～654 行。Gate 输出和校正偏置为 FP32。模块化路径先选专家，monolithic 直接接收 logits。分数 s 用于取权，s+b 只用于选择。单组回退虽然会计算组分数，唯一的组始终保留。
- grouped_topk_router.py 第 42～57、104～178、314～376 行，envs.py 第 1714～1716 行。显式无覆盖时融合开关默认开启，CUDA、非空偏置、组数和 k 均不超过 32。经 _custom_ops.py 第 2370～2429 行和 csrc/moe/torch_bindings.cpp 第 159、189 行进入 CUDA。关闭开关时按 PyTorch 分支单独核验。
- grouped_topk_kernels.cu 第 410～411、867～925、934～1043、1195～1314 行。单组按首个可容纳规格命中 896/16 block 路径。每个 worker warp 处理 256 个候选，4 个 worker 各保留 16 个，再归并 64 个。无效输入或偏置排除，正负零统一。有限输入的 sigmoid 用 0.5 × tanhf(x/2) + 0.5。moeTopKFuncs.cuh 第 47～65、304～359 行按分数及 65535−索引取最大，有限同分优先小索引。选择不足时不将无效槽索引推断为有效专家。
- CUDA 正常槽权重为原 s × (1 / (Σs + 1e-20))。若全部候选无效，归一化分支写 1/16，若候选有效但原分全零则权重全零。padding 最终写 0 和 -1。PyTorch 分支对原 s 直接除以和，和为零时不能报告为正常零权重。同分跨越第 16 位时不假定固定子集，sorted 不能证明索引优先规则。
- 两条路径在 grouped_topk 出口均为 FP32 权重与 INT32 索引。每步输入 logits、校正偏置各 896 个元素，输出权重、ID 各 16 个元素。base_router.py 第 276～289 行仍可能转换索引。边界字节不累加到模型小计。小例按 FP32 舍入近似检验数学行为，不模拟设备 tanhf、编译器或并行归约的逐位结果。

## 5. F04-B 结果与复现

2026-12-23 使用第 3 节相同的模型快照和 v3 基准输入，检查 92 个路由模块、每层 10 个逻辑算子及其输入与索引消费关系。Gate 和 latent down 投影共用隐藏输入。全部 Gate 权重头部为 BF16 [896,7168]，对应 IR 逻辑矩阵 [7168,896]。校正偏置头部均为 F32 [896]。每层 grouped_topk 调用边界的 logits 和偏置各 3584 B，返回权重和索引各 64 B。只统计接口有效数据，不含 Gate 投影本身或库内中间量。

| 条件 | 融合 CUDA | PyTorch 回退 |
| --- | --- | --- |
| 原分 [0.75,0.5,0.25]，偏置 [0,0,1]，k=2 | 选 2 和 0，专家 2 权重为 0.25 | 相同 ID 与权重对应关系，展示时按 ID 排列 |
| 896 个相同有限分数，k=16 | 选 ID 0～15 | 仅限定候选集合 |
| 选中分数均为 0，候选有效 | 16 个零权重 | 0/0，报告不输出伪造的有限权重 |
| 全部 logits 非有限 | 16 个 1/16，无有效 ID 保证 | 不给出确定值 |
| 部分候选无效且不足 k 个 | 无效槽权重 0，ID 记空 | 不给出确定值 |

单组路由仍可分多个 worker warp 执行。测试对 255/256、511/512、767/768 及末尾 895 构造跨段并列，通过各段局部选 16 后再归并，独立对照全局排序和原分取权。负例覆盖误用 corrected 取权、不同隐藏输入、错位形状、断边、错误归一化算子、头部与覆盖缺失。此处为静态证据和数学小例，未运行 CUDA。

```bash
.venv/bin/python -m model2hardware.linear_path_sources --routing-kernel
D=outputs/m2f04/routing/replay
.venv/bin/python scripts/audit_kimi3_routing_semantics.py outputs/m2f03/integration/acceptance/baseline/analysis.json --output "$D/routing.json" --csv "$D/routing.csv"
.venv/bin/python -m pytest -q tests/test_routing_semantics.py tests/test_source_bundle.py
```

输入也可用[开发文档](DEVELOPMENT.md#f03-c3-显式-triton-mla-配置)重建。正式输出在 `outputs/m2f04/routing/verified/`。JSON 包含证据与条件案例，CSV 列出层号、节点、两个权重名称和头部摘要。92 行逐项一致，两次导出字节相同。各样例中的 ID 与权重均为合成数据。

| 文件 | SHA-256 |
| --- | --- |
| routing.json | `b76b5b188168fdd5850a02cd9236f72021ec9fc5375b9d8cf41511e465dfaf08` |
| routing.csv | `195925533bb0bfa51d356578a368137a43f987e09aff08a2b246bc57960da105` |

## 6. F04-C 输出链的条件与结论

固定 F03 v3，单请求、单步、TP=PP=1。以下为普通 V1 GPU runner、未分片采样、无投机的静态路径。限定成功的 eager BF16 调用、权重与输入类型匹配、普通未量化输出头，无编译替换、autocast、适配器、额外覆盖或自定义 sampler。v3 的 greedy 边界本身不能证明这些运行开关。行号均对应本规格第 2 节的 vLLM 提交。

1. **选行和最终 Norm**。以 `vllm/` 为根，`v1/worker/gpu/model_runner.py:1703–1751` 按 logits_indices 选行。普通 K3 model_state 沿 MambaHybridModelState、DefaultModelState 继承 `v1/worker/gpu/model_states/interface.py:247–258` 的委托。`models/kimi_k3/nvidia/model.py:1089,1324,1523–1554,1584–1593,1632–1640,2075–2079` 将最终 Norm 延至 compute_logits。latency_specialized 可提前处理，不能重复收费。最终 AttnRes 输出的逻辑形状为 [1,1,7168]，选中一行进入二维计算。每行计算 `y = w * x / sqrt(mean(x²) + 1e-5)`，eps 取固定文本配置。按 F01 的 native/vllm_c 同类型返回条件，BF16 输入得到 BF16 输出，具体 provider 未选。公式不承诺中间舍入顺序。
2. **LM head**。两个 BF16 头部分别为 `language_model.model.norm.weight` [7168] 和 `language_model.lm_head.weight` [163840,7168]。后者在图中使用 [7168,163840] 的逻辑方向。无偏置 `y Wᵀ` 每步 1,174,405,120 MAC，按每次 FMA 两次浮点操作计 2,348,810,240 FLOP。检查 `model_executor/layers/vocab_parallel_embedding.py:70–89,310–326,583`、`model_executor/layers/quantization/mxfp4.py` 的 get_quant_method、K3 的 `low_latency_gemm.py:1042–1093` 和 F01 的 skinny 计划。完整 TP1 头形状未命中固定计划。沿 F01 普通 CUDA、非 batch-invariant、二维无偏置 F.linear 条件推导输出存储 BF16，累加精度未知。
3. **投影类型与后处理**。`config/model.py:2565–2586` 和 `model_executor/layers/logits_processor.py:73–120,136–199` 区分 head_dtype。未覆盖时沿用模型类型。TP1 无 gather，词表大小 163840 无需裁掉填充，soft cap 未启用，scale 默认 1。显式 FP32 头在满足 CUDA 条件时可直接用 mm 的 out_dtype 得到 FP32。此路径与先生成 BF16 logits 再转 FP32 的舍入结果可能不同。
4. **采样前处理**。runner 在 sampler 前可原地施加 grammar mask。本例关闭该选项及惩罚、强制生成、回放、logprobs 等。`sampling_params.py:619–624` 在零温度下设置 top_p=1、top_k=0、min_p=0。`v1/worker/gpu/sample/states.py:41–73,105–148` 将 top_k 规范为全词表。`v1/worker/gpu/sample/sampler.py:99–106,227–266,275–357` 在整批无处理需求时直接复用 logits。若处理器或思考预算等触发处理，则先复制到 FP32，再依次执行处理器、思考预算、温度、min_p 和后续 top_k/top_p。greedy 排除融合随机采样。两个过滤参数均为空时 `v1/sample/ops/topk_topp_sampler.py:198–211` 直接返回。
5. **两级 greedy**。`v1/worker/gpu/sample/gumbel.py:183–212,320–390,441–486` 加载后转 FP32，可选 FP64 归约。温度为零不加 Gumbel 噪声。160 个 1024 元素块各自返回最大值和全局 ID。条件参考采用 PyTorch 2.14.0 固定提交的 CI pin，Triton `675c59878aa2280b31f722aaf42b825fcee21de8`，`python/triton/language/standard.py:147–183` 的 tl.max 默认并列取较小索引。合并时将块数补至 256，屏蔽无效位置，优先选择首个上报 NaN 的块，否则取首个最大块。无 NaN 时并列选最小全局 ID，包括全负无穷。块内比较对 NaN 没有同样保证，原始行含 NaN 时不预测 ID。该 pin 不证明部署版本。163839 次比较只描述数学 argmax，未推断硬件指令数。

| 每步条件数据 | 字节 | 计量边界 |
| --- | ---: | --- |
| 最终 Norm 权重 / LM head 权重 | 14336 / 2348810240 | checkpoint 头部，未推导实际重载或转置副本 |
| 选中行 / 归一化结果 | 各 14336 | BF16 逻辑载荷，物化和别名待核验 |
| BF16 logits / 可选 FP32 行 | 327680 / 655360 | 旁路复用原行，kernel 加载转型不自动产生整行副本 |
| 局部最大值 | 640 或 1280 | FP32 或 FP64 数组，先写再读，互斥 |
| 局部 ID / 胜出 ID / 采样结果 | 1280 / 8 / 8 | INT64 数组写、单个 ID 读、结果写，止于 sampler |

这些载荷不含所有元数据、不汇总为 HBM 流量或临时峰值。v3 和历史 I01～I03 将 logits_processing 标为 unsupported。A/B/C 均为独立审计。[产品接入规格](M2_F04_INTEGRATION_SPEC.md)已确定 v4 条件、公式版本、唯一计费和验收场景。I01 保持旧数值，I02 已接入门控 Norm，I03 已接入融合单组路由，I04 在固定 greedy 条件下接入 BF16 同址透传和两级归约。I05 基准报告已通过用户人工审阅，F04 在显式 v4 范围内关闭。Q04 和 M2 继续开放。

## 7. F04-C 复现与结果

```bash
.venv/bin/python -m model2hardware.linear_path_sources --output-chain
.venv/bin/python -m model2hardware.linear_path_sources
.venv/bin/python -m model2hardware.torch_linear_sources
D=outputs/m2f04/output/replay
.venv/bin/python scripts/audit_kimi3_output.py outputs/m2f03/integration/acceptance/baseline/analysis.json --output "$D/output.json" --csv "$D/output.csv"
.venv/bin/python -m pytest -q tests/test_output_semantics.py tests/test_source_bundle.py
```

正式产物取 `outputs/m2f04/output/final/`，重复导出字节一致。CSV 的 9 行对应 6 个 Norm 算子、投影、未展开后处理和 argmax。JSON 保留条件、证据、独立数值小例与计数。测试覆盖近零 Norm、投影方向、块内和 1023/1024 跨块并列、末端 ID、无穷、NaN、BF16 舍入并列及图、权重、计数负例。未运行上游代码或 GPU。

| 文件 | SHA-256 |
| --- | --- |
| 输入 analysis.json | `522992c161fffa1dbf2564d84dc2797f7731f80fde9207fdd9dc76bc77fbd14a` |
| output.json | `fff67d4702459bbe257be6b66ef493417dcd511873065bd4fb7488c04d302c97` |
| output.csv | `74d532fea0ad82f7cfe80ed28b10a18226e835f85bd2bd8811c123eb431a7595` |
