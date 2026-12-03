# KIMI 3 Decode 运行时分析基线建议表

日期：2026-12-02。状态：**R01～R13 已由用户整组确认采纳**。已进入配置与独立 KDA 核验报告实施；产品 Scenario、schema、默认行为及旧分析结果保持不变，见 [配置与核验规格](M2_RUNTIME_BASELINE_SPEC.md)。

已采纳的选择建立一套**未分片、单请求、可逐模块核验的静态分析基线**：通用模型激活采用 BF16，保留官方专家量化，KDA 采用 Triton Decode、BF16 卷积状态和 FP32 递推状态，MLA 采用 BF16 潜空间缓存。先固定影响容量与访问的条件，再核验各模块实际布局与物化。

这套基线用来表征整个模型工作负载，不是单张 GPU 的部署承诺，也不限制后续 ASIC、FPGA 或其他器件的分析。选择 NVIDIA vLLM 实现作为静态证据，不代表推荐 NVIDIA 硬件。TP=1 等设置表示不拆分当前逻辑图；完整模型能否部署、需要多少设备不在本次建议范围。

R01～R13 不再待用户确认；Q01～Q05 是开发技术核验项，不因配置采纳自动关闭。

## 已确认的条件

这些项目沿用 [M1 执行基线](M1_ANALYSIS_SPEC.md)，无需重新确认。

| 项目 | 已确认值 | 对分析的约束 |
| --- | --- | --- |
| 模型 | `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c` | 配置、索引和头部均来自固定快照；参考 HTML 不定义参数 |
| 静态运行时 | vLLM v0.34.0，`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | 不随上游默认值或最新版本改变 |
| 阶段与工作负载 | 文本 Decode，B=1，每步 1 token，无投机解码 | 不包含 Prefill 计算、并发调度、视觉分支或多 token 验证 |
| 历史长度 | 示例 S=4096，允许合法输入；S 不含当前 token | 本步注意力可见长度为 S+1；上限仍从固定配置读取 |
| 速度与输出 | 单请求 Token/s 由用户必填；输出至 logits、greedy/argmax、更新状态 | 不把演示值 20 当默认目标；不预测 TTFT/TPOT/E2E |
| 计算与缓存表示 | 潜空间 MLA，FMA=2 FLOPs | 不混入展开式 KV；存储、计算、累加精度分开 |

## 已采纳的运行时条件

表内参数名用于说明固定 vLLM 源码中的选项，**不是当前 `model2hardware` CLI 已支持的参数**。证据编号对应文末的固定来源。

### 执行路径与精度

并行缩写：TP 为张量并行，PP 为流水线并行，DP 为数据并行，DCP/PCP 分别为 Decode/Prefill 上下文并行，EP 为专家并行。

| ID | 项目 | 已采纳值 | 原因与影响 | 依据 |
| --- | --- | --- | --- | --- |
| R01 | 分片和并行 | TP=PP=DP=DCP=PCP=1；EP、sequence parallel 关闭 | 与当前未分片 IR 对齐，先不引入跨 rank collective、复制和通信开销；不承诺单卡可运行 | M1/M2 范围；S3、S5 |
| R02 | 全模型 Decode 路径 | 使用普通模型路径，不启用 `latency_specialized`；固定源码中 `additional_config.decode_backend="auto"` 对应普通路径 | 避免切入另一套 specialized executor 和额外权重副本；这里的 `auto` 是已核验的路径开关，不是 KDA 后端自动选择 | S9 `specialized_decode_config` |
| R03 | 通用模型 dtype | 显式 `model_config.dtype=bfloat16`；通用非量化线性层激活以 BF16 为核验起点 | 与官方配置一致；不能据此把 Norm、门控、专家 kernel 内部量、logits 或全部权重统一写成 BF16 | S1、S2、S3 |
| R04 | 专家量化 | 保留官方 `compressed-tensors / mxfp4-pack-quantized`；4 bit 数值、32 元素一组、8 bit scale | 不为简化核算将全部专家展开成常驻 BF16。packed/scale 是 checkpoint 事实，运行时重排、激活量化和临时反量化仍逐项核验 | S1；C2 权重审计；S3 loader |
| R05 | KDA 普通 Decode | `additional_config.kda_decode_backend="triton"` | 优先核验已取得源码的卷积更新和 packed recurrence 边界；不以该选择声称性能最佳 | S4 `resolve_kda_decode_backend`；S7 |
| R06 | KDA 投机与初始化分支 | 无 speculative config、`num_spec=0`；`kda_spec_decode_backend="native"`；`kda_prefill_backend="triton"` | 明确固定未使用分支的初始化条件，避免后端自动选择带来额外驻留。spec 的合法选项是 auto/native/flashinfer，不能填 triton。Prefill 设置只约束初始化，不扩展首版计算范围 | S4 两个 resolver 及构造函数 |
| R07 | KDA 状态格式和方向 | `mamba_cache_dtype="bfloat16"`；`mamba_ssm_cache_dtype="float32"`；显式 `VLLM_SSM_CONV_STATE_LAYOUT=SD` | 卷积历史为 BF16，长期递推状态为 FP32；SD 将通道置于最内连续维，与所读实现一致。两种状态不能合并成一个 dtype | S2、S6 |
| R08 | MLA cache/query | 显式 `cache_config.cache_dtype="bfloat16"`，配合 R03；使用现有潜空间表示 | 首个基线不引入 FP8 cache/query 转换、scale 和 656 B 特殊格式；不等于 QK/softmax/PV 所有中间量都物化为 BF16 | S2、S5、S8 |
| R09 | 特殊参数及累加精度 | A_log、dt_bias、卷积基础权重、路由 correction bias 保留已证实的 FP32；累加精度逐算子确定 | 不让通用 BF16 覆盖显式 FP32。已证实的递推/归约 FP32 可保留，普通 GEMM、专家与输出未核实部分仍未知 | S3、S4、S7；M1-D02 |

R03、R07、R08 是**主动选择的分析条件**，不是“从 checkpoint 推导出所有运行格式”的规则。R06 中 spec 的 `native` 也不等于普通 Decode 的 `native`，两个选项用途不同。

### 驻留和访问边界

| ID | 项目 | 已采纳值或口径 | 原因与影响 | 依据 |
| --- | --- | --- | --- | --- |
| R10 | 请求状态复用 | 关闭 prefix caching；`mamba_cache_mode="none"`；不启用 RecoverSSM/ReplaySSM 等恢复或历史记录机制 | 本次只有一个活动请求，先分析其当前状态，不引入前缀共享、检查点与投机恢复缓冲区 | S2、S4；M1 单步范围 |
| R11 | 权重驻留 | 一份未分片文本权重；全部路由专家保留；不建模 CPU/NVMe offload、权重流式换入或跨设备复制 | 总专家容量与 top-k=16 的本步工作集分开。未被本步使用的参数不自动从驻留量删除；加载重排后原参数是否保留按实现判断 | S1、S3；M1/M2 容量规则 |
| R12 | 状态容量 | 先核验一个活动请求的有效状态 payload；服务器预分配池和分页开销另列待核验，不默认等于有效 payload | KDA 每层一个有效 state slot；MLA 分别记录 S 与 S+1。slot 0 可能为 null slot，不能把 B=1 解释成只需一个物理池槽位 | S5、S6、S7；M2 第三批 |
| R13 | 中间量和访问计数 | 按已核验的融合区域边界计逻辑 payload；区域内部不按每条语义边收费；独立物化则按真实读写收费 | 不重复计 gather/专家消费、cache append/state write 或融合内部 FP32 中间量；不同区域重复读取仍分别计数 | M1 F-TRAFFIC-1；M2 第三批 |

R13 延续现有“逻辑 payload”口径，不计 kernel 分块重复加载、cache line 事务或物理 HBM/SRAM 流量。CUDA Graph、编译模式、分配器缓存等若改变物化或生命周期，必须附在具体区域条件中；本建议不把它们统一设成无开销。

## 按已采纳条件推进的核验

1. **KDA 可选副本的分配条件可以确定。** 在 R05/R06 下，`decode_backend != triton OR spec_decode_backend == flashinfer` 为 false，因此该源码中的 `decode_conv1d_weight` 和 `decode_norm_weight` 不分配。仅能关闭这两类副本的未知项，不能据此推断所有工作区为零；也不能修改旧的、未选择配置的 C3 结果。
2. **KDA packed recurrence 边界可补入明确 dtype。** 卷积输入、卷积输出、gate/beta 和递推输入输出逐一核验后，可应用现有条件计划。A_log、dt_bias 和 state 的 FP32 存储与运算仍需各自对应；slot index 宽度必须追溯普通 Decode 的生产端，不能从 `.to(int64)` 运算或投机缓冲区反推。
3. **MLA cache/query 可先收敛到非量化路径。** 新 token 写入 576 个 BF16 元素，不复制整个历史缓存。具体 attention backend 的重复访问、head padding、工作区和物理页布局仍需核验，不能仅凭 cache dtype 声称完整流量已知。

以下数值展示上述选择的影响，沿用 M1 F-STORAGE-1，属于**条件化有效状态 payload**，不是新的产品指标或服务器预分配容量。KDA 状态已接入独立开发报告，未回填旧 IR；MLA 各行仍为公式示例。激活、权重、页尾空洞、null slot、元数据与额外工作区均不在这些小计内。

| 对象 | 条件与计算 | payload |
| --- | --- | ---: |
| KDA 单层递推状态 | TP=1、FP32：`96×128×128×4` | 6291456 B |
| KDA 单层卷积历史 | BF16、W=4、无投机：`3×96×128×(4-1)×2` | 221184 B |
| 69 层 KDA 活动状态 | `69×(6291456+221184)` | 449372160 B |
| 24 层 MLA 步前历史 | S=4096、BF16：`24×4096×(512+64)×2` | 113246208 B |
| 24 层 MLA 步后历史 | S+1=4097、BF16：`24×4097×576×2` | 113273856 B |
| MLA 当前 token 新增 payload | `24×576×2` | 27648 B |

最后一行只描述 cache payload 的新增量，不包括 query 输出或寻址数据，不能当作全模型写入量。

## 不宜靠用户选值替代的技术待核验项

下列问题属于开发核验，不要求用户猜测 kernel 名称或未知参数。R01～R13 已确认，以下未解决项继续显式未知。

| 问题 | 当前建议 | 关闭条件 |
| --- | --- | --- |
| Q01 MLA 具体 attention backend | 先固定 BF16 潜空间路径；优先核验源码提及的 `TRITON_MLA`，但不宣布已经选定或兼容 | 固定同一 commit 的 selector/backend 实现，核验 head_size=576、头数、dtype、平台要求、分页布局及 scratch；完成后提出具体选择，不让 `auto` 静默决定 |
| Q02 MoE 具体量化 backend | 保留 MXFP4，采用非 MegaMoE 分支作为核验方向；不直接假定 `moe_backend=triton` 支持该格式 | 补齐 compressed-tensors/MXFP4 loader、支持的专家后端、packed/scale 重排及激活精度。MegaMoE 在固定实现中要求 EP，与 R01 不匹配 |
| Q03 页大小与状态池容量 | 暂不指定部署池大小；不直接套 CacheConfig 的默认 block_size | 对齐 hybrid KV manager、后端页要求、保留 null slot、页尾 padding 和状态复制；必须区分有效请求 payload 与实际分配容量 |
| Q04 Norm、路由与输出 | 保留 KDA 外部 Norm eps、路由极值/tie、logits 转型等缺口 | 固定相关依赖/实现来源，核验公式与物化；不得用 HF eps 或“通常 FP32”填空 |
| Q05 普通投影和临时峰值 | 继续核验融合投影 padding、加载期 MLA 副本、AttnRes block 写入及缓冲区复用 | 取得布局、生命周期及必要编译条件；未闭合前不将全部 Tensor 容量相加作为峰值 |

Q01/Q02 可能对硬件架构或依赖版本施加条件；若需要改变已采纳的分析条件，应说明冲突并重新评审，不能拼接互不兼容的 kernel 形成所谓“完整 vLLM 配置”。本表因此不是可直接启动 vLLM 的完整命令行。

## 实施顺序与当前边界

R01～R13 已确认，实施分为三步：

1. 配置表达与校验先落在独立开发 profile；严格区分两类 KDA 状态 dtype，记录身份和哈希，完整校验已采纳的组合，不修改旧默认值。`cache.py`、specialized 入口、MLA cache insert 的固定哈希已接入独立报告来源校验。产品新 plan、条件键和容量范围的接入设计见 [配置规格](M2_RUNTIME_BASELINE_SPEC.md)，接口变更仍待评审。
2. KDA 开发报告先关联已有节点/状态 ID，核验有效状态 payload、两类不分配的副本和 recurrence 已知边界；使用 `outputs/m2c4/`，保留旧产物。报告独立，不将未闭合的边界激活/index 格式补成 BF16/int64，也不向旧产品指标叠加参数读取。
3. 继续 MLA、MoE、普通投影和输出核验。完整结果之前保留 `partial`、`not_verified` 以及受影响的未知数值；Q01～Q05 的关闭不由用户同意代替。

Token/s 的需求换算和完整 kernel/collective 对照仍在 M4；M3 可使用明确标注缺口的部分产物制作原型，本建议不启动新里程碑。

## 固定来源索引

文件哈希、采集时间和 URL 以 [M0 manifest](../evals/m0/baselines/kimi3-c7945ea0/manifest.json) 为准。本表引用同一固定提交的已有公开资料，没有更新来源版本。

| 编号 | 固定来源 | 关键依据 |
| --- | --- | --- |
| S1 | [官方 config.json](https://huggingface.co/moonshotai/Kimi-K3/resolve/c7945ea0e737dcaddd22c68ddb7639b1407c081c/config.json) | `text_config.dtype`、层/头/状态尺寸、专家量化配置 |
| S2 | [vLLM cache.py](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/cache.py) | BF16 cache 选项及与 model dtype 的约束；Mamba dtype/cache mode |
| S3 | [KIMI model.py](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/model.py) | MegaMoE 的 EP 条件、router、padding 和 packed 权重 loader |
| S4 | [KDA 实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/kda.py) | 三个 backend resolver、显式 FP32 分配、可选副本和普通 Decode 调用链 |
| S5 | [MLA 实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/mla.py) | 后端选择、cache spec、加载后权重处理和 cache/query 条件分支 |
| S6 | [Mamba 状态工具](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_utils.py) | KDA 两类状态 dtype/shape；SD/DS 方向。KDA 专用方法优先于泛型配置注释 |
| S7 | [KDA fused recurrence](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py) | packed 单步边界、state 原地更新、有效正 slot、FP32 内部计算 |
| S8 | [MLA concat/cache insert](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/ops/fused_mla_key_concat_kv_cache.py) | BF16 query/cache 分支、当前 token 原地插入及独立 query 输出 |
| S9 | [Specialized Decode 入口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py) | 顶层 decode_backend=auto 返回普通执行路径；与 KDA 的 auto 含义不同 |

历史检查：建议表编制时，311 个固定来源哈希离线复核通过，条件 payload 按整数公式独立复算。采纳后的实现与验收另见 [配置与核验规格](M2_RUNTIME_BASELINE_SPEC.md)及 `AI_WORKLOG.md`，不以此前 C3 测试代替本批验收。
