# KIMI 3 Decode M0 基线核验

核验日期：2026-11-27；参考图来源说明更新：2026-11-30。状态：首轮资料与主路径核验已完成，待 Reviewer 审阅；未宣布 M0 全部验收通过或模型数值实现完成。

已固定官方 KIMI 3 快照，获取配置、完整文本实现、权重索引及全部 96 个分片头部，并与固定 vLLM 源码交叉核对。可以开始依据真实结构设计适配器，不再依赖参考 HTML 推算结构。最重要的修正是：本快照为 69 层 KDA 与 24 层 NoPE MLA，不启用参考图中的 DSA 索引器或 RoPE 旋转。

本轮不运行模型，不下载权重 payload，不进行 Profiling，也不实现产品功能。采集脚本、离线核验脚本与复现方法见 [M0 工具说明](../evals/m0/README.md)。这些脚本及其审计文件不构成产品 schema 或接口契约。

## 固定来源和证据包

| 来源 | 固定版本 | 已取得的证据 |
| --- | --- | --- |
| 官方 HF `moonshotai/Kimi-K3` | `c7945ea0e737dcaddd22c68ddb7639b1407c081c` | 官方 API 将发现 revision `main` 解析至此；配置、实现、说明、索引及全部分片头部 |
| vLLM v0.34.0 | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | 固定提交文件树、注册表、KIMI 3 实现及状态/激活等依赖，共 204 个源码或配置文件 |
| 本地参考 HTML | `KIMI-3.1-运算图.html` | 用户说明为大模型参照 DeepSeek 示例生成，可能混入其他模型路径；只作展示与差异核对，不是独立模型证据，未修改文件 |

官方固定版本入口：[模型文件](https://huggingface.co/moonshotai/Kimi-K3/tree/c7945ea0e737dcaddd22c68ddb7639b1407c081c)、[配置](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/config.json)、[文本实现](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/modeling_kimi_linear.py)、[顶层实现](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/modeling_kimi_k3.py)、[vLLM 实现](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3)。

公开证据已按用户确认的目录策略完成复制式迁移，文件字节与原始收据保持不变：

- 模型资料：`sources/models/moonshotai/Kimi-K3/c7945ea0e737dcaddd22c68ddb7639b1407c081c/`。
- vLLM 相关源码：`sources/runtimes/vllm/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/`，不是完整安装或完整 checkout。
- 来源清单：[evals/m0/baselines/kimi3-c7945ea0/manifest.json](../evals/m0/baselines/kimi3-c7945ea0/manifest.json)，约 127 KB，纳入版本管理。
- 重新生成的核验结果：`outputs/m0/kimi3-c7945ea0/`，五个文件与迁移前逐字节一致。

原始下载文件和分析产物不入 Git，允许 AI 静态读取公开资料及非敏感 JSON/CSV/HTML；`outputs/private/` 和其余敏感路径仍禁读。目录与访问规则见 [公开来源资料](../sources/README.md)。原临时目录 `/tmp/model2hardware-m0-tQwYmC/` 完整保留，日常核验不再依赖它。

证据包包含 311 个来源文件/响应/头部记录及 `manifest.json`；清单记录请求 URL、下载字节数、SHA-256、适用的 commit 和范围。完整模型小文件与索引分别校验官方 Git blob ID 或 LFS SHA-256；204 个 vLLM 文件均与固定 Git 文件树的 blob ID 一致。头部只校验本地取得的头部字节、索引映射和文件长度，不声称已校验整个权重 payload 的哈希或数值。

关键文件 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `config.json` | `9710e121a58d03ac92c8d6da287a19541994319afbbe6d6202af001ffd379213` |
| `configuration_kimi_k3.py` | `735eb9ebe593e17d231e08e1df7f7be9b5ee0e079f511aa201f9572077b416ae` |
| `modeling_kimi_linear.py` | `9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a` |
| `modeling_kimi_k3.py` | `b9171c96726eda55234c92ac8dfae7e24c512fda68968ae8f2c3782b42665ea2` |
| `model.safetensors.index.json` | `a1c5210650ce71d2d3ae9ec5a101ac4afd3cf4b10091be589853437eb967febd` |

本次 `manifest.json` 的 SHA-256 为 `e4bc86eaac34372e0488a4b92b032a6fd779e254b0413dc5ff65028c2fcb9b36`。重新采集的获取时间及 API 统计可能改变清单哈希；固定源文件哈希与确定性分析数值应分别检查，不能以清单时间戳变化判断模型变化。

## 本次审阅场景

按开发方案的建议基线审阅：文本、batch 为 1、当前输入长度为 1、已有历史缓存与递推状态、推理模式、普通自回归。取 `S = 4096` 作为后续测试候选，`S` 为本步前已缓存的 token 数，本步处理后为 `S + 1`。已有状态用元数据表示，不需要运行 Prefill。

模型本体边界是 token ID/已有状态到 logits/更新后状态。greedy/argmax 作为建议的生成边界扩展，仍由 M1 场景 SPEC 明确，不冒充模型 `forward` 内部算子。无图像输入、无 labels、无投机/MTP、无 beam search；这些未启用分支不纳入当前图。未选择物理芯片或并行拓扑，未分片维度不代表模型可放在一个芯片上。

## 关键参数和逐层组成

以下数值来自固定 `config.json` 的 `text_config`，字段语义由同快照的 `configuration_kimi_k3.py` 与文本实现核对。

| 项目 | 值或规则 |
| --- | --- |
| 层数 / 隐藏维度 / 词表 | 93 / 7168 / 163840 |
| 层号 | 配置列表从 1 起；源码 `layer_idx` 从 0 起，`is_kda_layer` 使用 `layer_idx + 1` |
| MLA 层 | 配置层号 4、8、12、…、92，以及 93，共 24 层；其余 69 层 KDA |
| FFN | 源码第 0 层 dense，后续 92 层 MoE；dense 中间维度 33792 |
| KDA | 96 头，每头 128 维；短卷积宽度 4；full-rank 输出门控；gate 下界 -5 |
| MLA | 96 头；Q rank 1536；KV rank 512；Q 非共享部分 128、额外共享部分 64、V 维度 128 |
| 位置与输出门控 | `mla_use_nope = true`，`mla_use_output_gate = true`；字段 `qk_rope_head_dim = 64` 在此不是启用旋转的证据 |
| 路由专家 | 每个 MoE 层 896 个，单 token 选择 16 个；专家中间维度 3072 |
| LatentMoE | 路由路径从 7168 降到 3584，再回到 7168；加权专家结果经过 latent RMSNorm |
| 共享专家 | 配置数量 2；参考实现合并成中间维度 `2 × 3072 = 6144` 的一个 MLP，不能再乘一次 2 |
| 路由 | FP32 打分、sigmoid、校正偏置参与选取、top-16、对原 sigmoid 分数归一化；分组数量为 1 |
| 激活 | SiTU，beta 为 4，linear_beta 为 25；不是普通 SwiGLU |
| AttnRes | block size 为 12；按源码层索引 0、12、…、84 写入块，共 8 个块槽 |
| 最大长度 | `max_position_embeddings` 与 `generation_config.json.max_length` 均为 1048576 |
| 权重共享 | `tie_word_embeddings = false`；embedding 与 LM head 是不同权重 |

逐层自动检查得到以下组合；完整 93 行清单在证据包 `audit/layers.csv`：

| 注意力与 FFN 组合 | 层数 |
| --- | --- |
| KDA + dense | 1 |
| KDA + MoE | 68 |
| MLA + MoE | 24 |

## 权重存储核验

96 个头部共解析 497220 个 Tensor 条目，与索引逐名、逐分片匹配；分片内 data offsets 连续，头部长度加 payload 长度与官方声明的文件长度一致。82432 个路由专家实例均包含 w1/w2/w3 的 packed 权重及 scale，共 494592 个 Tensor。非专家文本权重共 2460 个，已按构造函数推导 shape 并核对，A_log 的 69 处存储差异单独保留。

| 检查项 | 结果及口径 |
| --- | --- |
| 文本模型 checkpoint Tensor 字节 | 1559965606912 B |
| 视觉塔 checkpoint Tensor 字节 | 802428928 B，不计文本模型权重范围 |
| 多模态投影 checkpoint Tensor 字节 | 92289024 B，不计文本模型权重范围 |
| 全 checkpoint Tensor 字节合计 | 1560860324864 B，与索引 `metadata.total_size` 相同 |
| dtype 条目数 | F32 为 506；BF16 为 2122；U8 为 494592 |

这些是文件中的 Tensor 存储量，不是运行时驻留量、单步权重读取量或硬件最低容量；不含 KV、递推状态、工作区、运行时重新排布或复制。

路由专家 w1/w3 的逻辑形状为 `[3072, 3584]`，实际 `weight_packed` 为 U8 `[3072, 1792]`、scale 为 U8 `[3072, 112]`。w2 对应逻辑 `[3584, 3072]`，packed 为 `[3584, 1536]`、scale 为 `[3584, 96]`。这与每元素 4 bit、每 32 元素一个 8 bit scale 一致；U8 容器不能当成 8 bit 逻辑权重。

注意力投影、共享专家、dense MLP 和 LM head 的存储格式不能沿用路由专家的 MXFP4 口径。配置有量化排除项；头部实际含 BF16 以及部分 F32。模型卡的 MXFP8 激活概述也不能替代每个逻辑边或实际 kernel 的 dtype 证据。

### A_log 存储形状差异

69 个 KDA 层的 `A_log` 在 checkpoint 中均为 F32 `[128]`，而配置和官方文本构造函数使用 96 头。vLLM `nvidia/kda.py` 的 `a_log_weight_loader` 按 TP 本地参数大小执行 `narrow`，能解释运行时取用的头数；这不是把 KDA 改为 128 头的依据。

M0 记录存储 shape 与逻辑 shape，不静默统一二者。直接用 HF 参考类加载该 checkpoint 的兼容性未验证；存储尾部为何保留 32 个元素也未由公开说明解释。首版不运行 HF 模型，但适配器须保留这个差异及来源。源码证据：[加载函数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/kda.py#L90)。

## Decode 主路径与算子审阅清单

下表是供适配器实现的逻辑算子族清单，不是已实现的 WorkloadIR，也不是已通过独立数值测试的公式库。源码位置均属于上述固定提交。Tensor 下标省略 batch=1 和单步长度=1 时，必须在正式 IR 中补齐。

| 路径 | 逻辑操作与数据变化 | 主要证据 |
| --- | --- | --- |
| 文本入口 | token ID → embedding lookup → `[1,1,7168]`；`pixel_values=None` 跳过视觉计算 | 顶层实现 `forward`，1113 行起；文本 `KimiLinearModel` |
| 场景与状态准备 | 读取历史长度，建立当前 cache position/必要 mask；已有 KDA 状态与 KV 作为输入 | 文本 `KimiDynamicCache`、`KimiLinearModel.forward` |
| Attention 前 AttnRes | 读取已有跨层块和当前 prefix；RMS 类归一化、打分、softmax、加权求和；块边界追加 prefix | 文本 `_forward_attn_residual`，973 行起；`_apply_attn_res`，1075 行起 |
| Attention 前 RMSNorm | FP32 中归约和 rsqrt，再按源码转回输入格式及乘权重 | 文本 `KimiRMSNorm`，226 行起 |
| KDA Q/K/V | 三个 `7168 → 12288` 投影、reshape 为 `96 × 128` | 文本 `KimiDeltaAttention`，477 行起 |
| KDA 短卷积 | 各通道宽度 4 的卷积与 SiLU；读写 Q/K/V 历史状态 | 同上；vLLM `causal_conv1d_update` |
| KDA 门控 | `7168 → 128 → 12288` 的衰减门投影；`7168 → 96` 的 beta 投影；bias、exp、sigmoid、下界约束 | 文本 KDA；vLLM 固定 vendored KDA recurrence |
| KDA 归一化与递推 | Q/K L2 norm、Q 缩放；旧状态衰减、预测误差、beta 缩放、外积更新、状态乘 Q 读出 | vLLM `ops/third_party/kda/fused_recurrent.py`；官方 KDA 调用参数 |
| KDA 输出 | `7168 → 12288` 输出门；每头 gated RMSNorm、reshape、`12288 → 7168` 输出投影 | 文本 KDA `g_proj / o_norm / o_proj` |
| MLA Q 投影 | `7168 → 1536`、RMSNorm、`1536 → 96 × 192`，拆为每头 128 与 64 | 文本 `KimiMLAAttention`，335 行起 |
| MLA KV 投影 | `7168 → 576`，拆为 512 与 64；512 维 RMSNorm；共享的 64 维不做 RoPE 旋转 | 同上；`rotary_emb=None` |
| MLA 参考展开 | `512 → 96 × (128+128)` 得到 K/V 部分，拼接共享 64 维 K，追加 KV | 文本 MLA `forward`、cache `update` |
| MLA 注意力 | 全部有效历史及当前位置上的 QK、缩放/mask、softmax、PV；不是 top-2048 稀疏访问 | 文本 attention 接口；vLLM 非 DSA MLA 分支 |
| MLA 输出 | 输出门投影与 sigmoid/逐元素乘、`96 × 128 → 7168` 投影 | 文本 MLA；vLLM `mla.py` |
| FFN 前 AttnRes | Attention 结果累加到 prefix，跨层加权读出，再做 FFN 前 RMSNorm | 文本 `_forward_attn_residual` |
| dense FFN | gate/up 两个 `7168 → 33792`，SiTU，`33792 → 7168` | 文本 `KimiMLP`，273 行起 |
| MoE 路由 | `7168 → 896` 的 FP32 打分、sigmoid、加校正偏置后 top-k；gather 原分数、sum/div 归一化 | 文本 `KimiMoEGate`，666 行起 |
| MoE 分发 | 路由索引、计数、排序/重排、gather、输出恢复；参考实现包含 host 控制操作，不视为算法必需的设备往返 | 文本 `moe_infer`，841 行起；运行时可融合替代 |
| LatentMoE 输入 | `7168 → 3584` 投影，为选中的 16 个专家提供输入 | 文本 `KimiSparseMoeBlock`，762 行起 |
| 专家计算 | 每专家两次 `3584 → 3072`、SiTU、`3072 → 3584`；逻辑精度与 packed 存储分开 | 文本 `KimiBlockSparseMLP`，242 行起；权重头部 |
| 专家汇合 | 按路由权重加权并 reduce；latent RMSNorm；`3584 → 7168` | 文本 `moe_infer`、`KimiSparseMoeBlock.forward` |
| 共享专家 | 两个 `7168 → 6144`、SiTU、`6144 → 7168`，与路由结果相加 | 文本 `shared_experts` 构造与调用 |
| FFN 后残差 | FFN 结果累加回当前 prefix，保留跨层依赖 | 文本 `_forward_attn_residual` |
| 模型输出 | 最终 AttnRes、RMSNorm、`7168 → 163840` LM head，输出 logits 和更新后状态 | 文本 `KimiLinearModel`、`KimiLinearForCausalLM` |
| 生成边界扩展 | 如选择 greedy，则对 logits 做 argmax 得到下一 token ID；不把分词/反分词算入模型阶段 | M1 场景 SPEC 待明确，不是本体 `forward` 的已核验操作 |

SiTU 在本配置下为 `4·tanh(gate/4)·sigmoid(gate)·[25·tanh(up/25)]`，参考实现中间计算使用 FP32，返回输入 dtype。不能替换为 SiLU 或省略对 up 的变换。依据：[官方 SiTU 实现](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/modeling_kimi_linear.py#L64)。

KDA 的物理状态按 `[V,K]` 排列时，固定 vLLM recurrence 可概括为：先对旧状态按 K 方向衰减，计算 `v - state·k`，乘 beta 后与 k 做外积更新，再用新状态乘 q 读出。Q/K 归一化、Q 缩放、衰减门和 beta 的计算都要单独表征；矩阵尺寸相同不意味着可以遗漏这些操作。依据：[固定 recurrence](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py)。

动态专家编号依赖实际输入。本工具只可在配置支持下给出激活数量及路由约束，不能把任意选定的 16 个编号当作真实推理轨迹。AttnRes 的块表示是本 token 的跨层暂存，不是跨 token 的 KV/递推状态。

## 语义图与运行时变换的边界

### MLA 有两种不能混算的表示

官方 HF 参考实现显式展开 K/V，按每个 token 的 K `[96,192]`、V `[96,128]` 维护缓存。固定 vLLM NVIDIA 实现的 Decode 使用低秩吸收路径：Q 的 128 维部分乘 `W_UK` 进入 512 维潜空间，拼接共享 64 维；读取潜空间 KV；潜空间输出再经 `W_UV` 回到每头 128 维。

因此 vLLM 的未分片逻辑 KV payload 可按每位置 576 个元素表达，但最终字节数还取决于 cache dtype、分页、布局和复制。不能把 HF 的已展开 KV 容量与 vLLM 的潜空间矩阵乘工作量拼成一个场景。M1 应给分析结果增加明确的实现方案/计数口径；M0 这里只记录差异，不要求首版同时实现两套后端。依据：[vLLM MLA Decode](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/mla.py#L701)。

### KDA 状态

在固定 vLLM 的未分片、无投机分支中，每层递推状态为 `[96,128,128]`；卷积历史的元素数为 `3 × 96 × 128 × (4-1)`，布局方向由实现决定。`mamba_ssm_cache_dtype=auto` 对 KDA 选择 FP32，也支持显式 BF16；不能将 FP32 当作所有场景的强制事实。状态参数由场景明确后才能换算容量。依据：[状态计算器](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/mamba_utils.py)。

### 运行时对照的确认程度

注册表、顶层类、文本类、注意力及 FFN 的选择条件已定位。入口按 NVIDIA/ROCm/XPU/TPU 分支加载不同实现，且每个平台还依赖 dtype、shape、cache、TP/EP 和后端参数选择 kernel。当前记录是静态条件映射，不是选定硬件上的实际执行 trace；collective 名称、次数和字节数不能在并行条件缺失时填入固定值。

## 与参考 HTML 的差异处理

用户于 2026-11-30 补充：`KIMI-3.1-运算图.html` 是借助大模型参照 `运算图的画法.html` 生成的，可能保留 DeepSeek 路径。因此，示例中的节点、参数和合计不能作为 KIMI 待实现功能的默认清单，也不能与其参考的 DeepSeek 图互相印证模型事实。此处记录的是用户说明的生成来源，不代表已逐项确认所有差异都来自 DeepSeek。

核验以 KIMI 3 固定快照为准：官方配置确定结构参数，权重索引和头部核对 Tensor 名称、存储 shape、dtype 与 packing；对应官方实现确认调用顺序、分支和无参数算子，固定 vLLM 源码补充条件化运行时对照。配置和权重表达逻辑/存储差异时分别保留，不用 HTML 裁决；无需下载完整权重数值。

对图中疑似混入的路径，按官方证据区分“本快照已确认不启用”“示例独有、无依据”“官方路径仍待解析”。前两类不作为正式图和需求合计的依据；第三类保留未知或不支持状态，不静默省略。MLA、MoE 等名称本身不能证明跨模型误用，应核对具体结构和执行条件。下表已有的 DSA/RoPE 结论来自固定快照交叉核验，而非仅凭本次生成来源说明作出的推断。

| 项目 | 固定官方证据 | 对实现的要求 |
| --- | --- | --- |
| DSA 索引器 | 模型配置无 DSA；官方文本路径为 MLA；索引无 DSA/indexer 权重；vLLM 的 `dsa_config` 默认为 None，`is_dsa_layer` 为 false | 当前图不加入索引投影、全历史索引打分、top-2048 和稀疏 gather；旧合计数值不可复用 |
| RoPE | `mla_use_nope=true`，官方 `rotary_emb=None`；vLLM MLA 默认 `use_rope=False` 且该模型分支未开启 | 64 维共享分量保留，但不加入旋转操作和旋转表读写 |
| FFN 汇总 | 1 个 KDA+dense、68 个 KDA+MoE、24 个 MLA+MoE | 按层实例汇总，不能先给全部 93 层加 MoE 再额外加 dense |
| 激活与权重格式 | checkpoint 的 packed/U8、BF16、F32 并存；激活精度需另查执行方案 | 不把所有边统一写 MXFP8，也不把全模型权重统一计为 MXFP4 |
| logits 格式 | 官方 LM head 前没有示例所示的无条件 FP32 转换；vLLM 后处理需另查 | 输出 dtype 绑定所选实现，不直接继承 HTML 标注 |
| 长度边界 | 总长度上限为 1048576；本项目定义本步后长度为 `S+1` | 参考场景“已有 1048576 再处理 1 token”不得自动视为合法，M1 明确边界测试 |
| 状态/访存 | KV 表示随实现改变，KDA 还有卷积历史；融合与驻留影响实际流量 | 不把图上边尺寸直接当作额外 HBM 读写；不使用参考图的瓶颈百分比作验收值 |

DSA 的交叉证据见 [vLLM 配置分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/transformers_utils/configs/kimi_linear.py#L231)及 [模型分支](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/model.py#L754)。判断仅针对当前快照和条件，不泛化到 KIMI 3.1 或其他版本。

## 未决问题与实施关口

参考图生成来源与其非权威定位已澄清；无需为复现疑似混入的 DeepSeek 路径新增开发要求。以下未决项涉及 KIMI 官方资料、实现表示或分析规格，不因参考图来源说明而自动关闭。

| ID | 问题或待审阅项 | 当前处理与责任关口 |
| --- | --- | --- |
| M0-01 | 官方 HF 与 vLLM 的 MLA 表示不同，影响工作量与缓存 | M1-D01 已由用户采纳：首个计划采用固定 vLLM 潜在空间 MLA；方案选择已解决，M2 配套实现计算与缓存并核验，禁止混算 |
| M0-02 | A_log 的存储 128 与逻辑 96 不同 | 已核验全部 69 层并找到 vLLM 截取规则；保留差异。若将来需实际执行 HF 类，再单独验证加载兼容性 |
| M0-03 | 外部 FLA/Transformers 的版本与完整内部算子展开 | 官方参考文件仅给版本下限/动态导入，未冻结完整依赖；KDA 数学分支有固定 vLLM vendored 证据。模型开发者在 M2 公式与算子实现前审阅依赖及等价边界，不能宣称已验证完整 HF 执行环境 |
| M0-04 | 激活/累加精度、cache dtype、量化后端与实际物化 | M1-D02 已采纳分开表达及 null 加原因；checkpoint 存储已有证据，逐算子/状态的运行格式与物化仍须在 M2 对应核算前核验，不能用 0 或 BF16 默认填补 |
| M0-05 | 所有逻辑算子的独立公式和小尺寸 golden | 本轮仅完成结构/元数据核验，未进行模型数值验收；M1 定公式口径，M2 建立独立测试 |
| M0-06 | 唯一 kernel/collective、并行参数和运行时条件 | M4 完成；现在可显示条件化/未解析，不阻塞公共图与契约设计 |
| M0-07 | 采样边界、合法最大历史长度、审阅场景冻结 | M1-D03/D04 已采纳 B=1、单步、默认 S=4096 及 greedy/argmax；构造入口校验配置摘要并读取上限，最大合法 S 为 1048575；目标速度必填。M2 仍须实现边界内全部算子 |

M1 工程和六项设计选择已落实，以本表约束 M2 的数值实现。M0 的关闭需要 Reviewer 审阅本清单、算子路径及差异处理；未经审阅不把 695 项自动检查等同于“所有模型算法和数值均正确”。

M2 已于 2026-11-30 启动，首条适配链路见 [M2 实施规格](M2_MODEL_ANALYSIS_SPEC.md)。首批部分图保留未展开区域和未知格式，仅计数部分稠密投影；本表 M0-03/04/05 等技术项继续有效，不因产物可导出而关闭。

2026-12-01：M2 B 已实现主要模块的逻辑算子展开，并为 SiTU、Norm、softmax、AttnRes、KDA 卷积/递推、潜空间 MLA 和动态专家路径补小尺寸数学核验。KDA 外部 Norm 默认 eps、运行格式/量化及输出处理等仍有显式缺口；这不是完整语义审计或 M0-03/04/05 的关闭结论。

同日 M2 C 已启动首批资源核算，补充逻辑操作计数、容量去重和访问计划的独立测试。已有 checkpoint 元数据仍不能直接作为运行时驻留量；完整权重绑定、运行格式/物化与临时峰值仍待核验，M0-03/04/05 不因此关闭。

随后 C 第二批将原固定索引和 96 个头部接入产品链路，2596 个逻辑权重完成映射；文本权重 497052 个条目包含两个本步未使用的 AttnRes 参数，文本 payload 1559965606912 B 与本报告一致。A_log、dt_bias 与路由 correction bias 的显式 FP32 参数容量已按未分片范围填入，已知小计 3747712 B；其他运行时容量、状态/缓存、访问与峰值仍未知。详见 M2 规格及 `outputs/m2c2/weight_storage_audit.json`，不关闭本表技术关口。

2026-12-02 C 第三批进一步核验 KDA 卷积 FP32 基础参数，已知容量小计增至 44445568 B；额外卷积/norm 副本是否分配仍由未指定的启动后端决定，保留未知。固定源码的布局、物化和访问条件记录在 `outputs/m2c3/runtime_layout_audit.json`；仅接入必要参数 payload 与 MLA 加载期视图计划，未选择的 Triton 条件区域不进入总流量。M0-03/04/05、完整容量和物化/访问关口仍未关闭，不修改原始收据或快照。

## 已执行验证

- 311 个证据文件的 SHA-256 离线核验通过；模型文件与 vLLM 文件的上游摘要交叉核验通过。
- 695 项自动检查通过，覆盖逐层组成、专家键覆盖、存储 shape、分片头部/偏移/索引/总大小和上游摘要。A_log 的 69 处差异显式列出，不计为被静默修正的匹配。
- 26 个标准库测试通过：原有 14 个采集安全与层号规则测试，以及新增 12 个目录解析和安全迁移测试；覆盖路径越界、符号链接、损坏来源、覆盖冲突和重复迁移等边界。
- 迁移前后 311 条来源记录的 SHA-256 与长度检查均通过，原始收据哈希不变；从新目录重跑 695 项检查全部通过，五个分析文件与迁移前逐字节一致。
- 首次 M0 核验使用 Python 3.13.13 和标准库 unittest。2026-11-30 已在项目 `.venv` 的 Python 3.12.14 下重跑 311 条来源、695 项审计和既有测试，五个产物与原报告逐字节一致；pytest/ruff/mypy 环境检查也已通过。当前可通过 `make preflight` 复现；未改依赖锁或 CI。
- 未执行远程 Python、真实模型、GPU 测试、Profiling 或图像验收。

机器可读产物位于 `outputs/m0/kimi3-c7945ea0/`，包括 `audit.json`、`parameters.json`、`layers.csv`、`tensor_samples.json` 和 `source_symbols.json`。`audit.json` 明确将 `runtime_execution_verified` 与 `complete_semantic_operator_audit` 置为 false，避免把元数据检查包装成完整执行验收。
