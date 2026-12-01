# M2 KIMI 3 Decode 模型分析实施规格

日期：2026-11-30。状态：M2 已启动，分批实现；本规格沿用 M1 已采纳的设计和 `0.1.0-draft.1`，不修改既有数据字段或发布稳定接口。

2026-12-01 更新：用户已采纳本规格的后续技术关口建议，作为后续实施依据；技术核验与验收状态不因方案确认而改变。

目标是把固定快照与已确认场景转为可审计的 WorkloadIR，再实现逐算子工作量、容量、逻辑读写及 JSON/CSV。只有完成全部路径表征和独立数值核验，才算 M2 完成。范围不包含 M3 界面、M4 速率预算/运行时整合或并发时延预测。

## 实施批次与完成条件

| 批次 | 内容 | 完成条件 |
| --- | --- | --- |
| M2 A 首条适配链路 | 固定来源校验、真实层组成、模块边界与状态端口、部分算子、JSON 与节点 CSV | 可离线生成及重新校验；缺口显式保留，产物与输入确定性关联 |
| M2 B 算子展开 | KDA、潜空间 MLA、AttnRes、MoE、SiTU、Norm、输出处理的逻辑算子与 Tensor | 主路径清单逐项闭合，shape/精度有证据，独立小尺寸测试通过 |
| M2 C 资源核算 | 全部算子计数、权重/状态/激活/工作区、逻辑读写、去重及层级汇总 | 无重复计数；未知传播正确；数值 JSON/CSV 可重复；审核后通过 M2 |

已实现 A；2026-12-01 按用户要求推进 B 的逻辑算子展开。`semantic_coverage=not_verified`、`analysis.completeness=partial` 保留；其 `model_analysis` 用途只区别于合成测试，不是完整支持声明。

## M2 B 逻辑展开与核验边界

采用既有契约的逐层节点、Tensor 与证据字段，不扩充 schema。以下为数学数据依赖，不承诺融合实现的逐位等价、实际指令顺序或中间 Tensor 的物化。独立测试使用小尺寸数值，不执行上游 Python 或真实模型。

| 模块 | 本批展开内容 | 核验重点 |
| --- | --- | --- |
| AttnRes | source 堆叠、平方/均值/eps/rsqrt、可学习打分、稳定 softmax、原始 values 加权归约、输出 Norm | 第 0 层无历史块时跳过打分；块写入的是 prefix，不是混合值或归一化值；保留跨层边 |
| KDA | Q/K/V 投影、卷积窗口/逐通道乘加/SiLU/历史移位；门控、L2 归一化、递推、输出门与投影 | 状态按 `[V,K]` 解释；先衰减，再预测误差、beta 缩放、外积更新，最后以新状态读出 |
| 潜空间 MLA | Q/低秩 KV 投影与 Norm、Q 吸收、逻辑 cache 追加、QK/缩放/softmax/PV、V 恢复、输出门 | cache 每位置 `kv_rank+shared_dim`；PV 只读 latent V；缩放为 `(nope_dim+shared_dim)^-0.5`，不是 latent 维度 |
| Dense 与共享 MLP | gate/up/down、SiTU 的 cast/scale/tanh/sigmoid/multiply | SiTU 两个分支都要软裁剪；共享中间维度已乘专家数，不再重复乘 |
| LatentMoE | 路由投影/sigmoid/校正/top-k/原分数 gather/归一化；latent 输入、动态专家分发/权重选择/批矩阵乘、加权汇合/Norm/上投影及共享分支 | 动态专家槽的 Tensor 形状含 top-k，但不指定真实专家编号；总专家 bank 与选中权重分开 |
| 输出 | 最终 AttnRes/Norm、LM head 与 greedy argmax | 保留尚未核验的运行时 logits 转换边界；不扩展采样策略 |

独立数值检查采用以下语义，特殊函数不在本批换算为 FLOPs：

- RMSNorm：`x * rsqrt(mean(x*x)+eps) * weight`；KDA Q/K L2 为 `x * rsqrt(sum(x*x)+1e-6)`。
- SiTU：`beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)`；系数来自固定配置。
- KDA：`q=L2(q)/sqrt(D)`，`k=L2(k)`，`g=lower_bound*sigmoid(exp(A_log)*(raw_g+dt_bias))`，`beta=sigmoid(raw_beta)`；`Dstate=state*exp(g)` 沿 K 轴广播，`delta=beta*(v-Dstate@k)`，`new_state=Dstate+outer(delta,k)`，`out=new_state@q`。
- MLA：`q_latent=q_nope@W_UK`，`scores=concat(q_latent,q_shared)@cache.T/sqrt(nope+shared)`，`context=softmax(scores)@cache_latent`，`out=context@W_UV`。W_UK/W_UV 为同一 kv_b 参数的互不重叠逻辑视图，加载期变换不计为每 token GEMM。
- 路由：top-k 在 `sigmoid(logits)+bias` 上选择，权重从未加 bias 的分数取得并归一化；分组数为 1。归一化微小常数按官方参考语义记录，运行时极值/tie 行为仍待核验。

资料读取扩大为原 M0 收据中的 12 个已固定文件，新增 recurrence、AttnRes、SiTU 和 causal conv 的源码校验；不改变来源收据或固定提交。明确 FP32 的逻辑步骤在 Tensor 运算字段中标注，未核验的存储/累加格式保持未知。

尚不能关闭 B 的精度与依赖核验关口：KDA 外部 `FusedRMSNormGated` 默认 eps；MoE 路由运行时依赖、专家 packed/scale 与计算格式；MLA cache/query 转换条件；分页/状态寻址及 logits 后处理。这些位置保留 `unsupported` 节点或未知字段，不用 HF 的参数替代 vLLM 未取得的默认值，也不宣称数值逐位一致。权重头部、物化/容量及所有非普通投影算子的计数继续进入后续核验与 M2 C。

本批普通投影沿用 F-MATMUL-1 扩充已知小计；批注意力矩阵乘、动态专家矩阵乘及非矩阵算子仍未计数，因此根节点总量仍为未知。展开后图规模超过原型 8 MiB 限制，CLI 输入上限提高至 128 MiB，保留超限拒绝与原序列化格式；不截断图、不改 schema、不覆盖 A 批产物。

## 输入与来源边界

- 模型固定 `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c`；运行时证据固定 vLLM v0.34.0 的 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。
- 复用 M0 的原始收据，不创建另一套来源 schema。首批仅支持已审阅收据，其 SHA-256 为 `e4bc86eaac34372e0488a4b92b032a6fd779e254b0413dc5ff65028c2fcb9b36`。更换收据须重新核验；不是自动接收其他模型版本的通用加载器。
- 只核验并读取本批实际使用的配置和源码资料；产物快照的文件清单只列这些资料，不冒称重新验证全部权重。全部 311 项来源核验继续由 `make preflight` 执行。
- 拒绝缺失、摘要不符和经过符号链接的来源路径。上游 Python 仅作文本证据，绝不导入、执行或安装；不加载权重 payload，不访问网络。
- 输入沿用 B=1、单 token、默认 S=4096、greedy/argmax、潜空间 MLA 的场景。目标 Token/s 必填。外部 Scenario 必须重新进行契约与固定基线交叉校验；未实现的格式覆盖、其他 plan/输出边界不能静默接受。

## 首批 IR 的表达范围

图采用未分片的数学数据依赖，保留 batch/token 两个逻辑维度；不是某设备上的 kernel 调度或实际布局。零基层号逐层实例化，按配置区分 KDA/MLA 和 dense/MoE；不从参考 HTML 读取结构。

| 区域 | 首批表达 | 尚未完成 |
| --- | --- | --- |
| 输入与 embedding | token ID、独立 embedding 权重、查表及 hidden shape | 权重存储元数据接入、物理读写 |
| Decode 元数据 | 显式未展开节点 | cache 位置、分页与必要 mask 的逐项处理 |
| 每层 Attention 前后 AttnRes/Norm | 未展开节点及 prefix、历史块的显式依赖 | 归一化、打分、softmax、加权和的内部算子 |
| KDA / 潜空间 MLA | 未展开节点及状态输入输出 | 内部投影、卷积/递推、attention、门控及量化 |
| 首层 dense MLP | gate/up/down 三个逻辑矩阵乘，SiTU 保留未展开节点 | SiTU 内部算子、精度与读写 |
| MoE | 每层未展开节点，保留全部路由/共享专家待展开原因 | 路由、latent、动态专家、共享专家及汇合 |
| 输出 | 最终 AttnRes、Norm、LM head、输出处理、greedy/argmax | 除矩阵乘外的资源计数及具体输出格式 |

`unsupported` 节点名称说明这是尚未展开的区域，不把它当成已完整表征的逻辑算子。保留所有已识别区域，不计算“已支持百分比”。分组节点只表达层级，其 `represented` 不证明后代全部支持。

AttnRes 按数学语义显式携带 prefix 与已写入的块。第 0、12、…、84 层产生块依赖；块是当前 token 内的跨层激活，不是跨 token 的持久状态。固定 vLLM 会延迟 prefix 相加并融合归一化，首批按等价数据依赖表征，不声称逐 kernel 对齐。不得为方便显示删除跨层边。

KDA 逻辑递推状态为 `[1,H,D,D]`，卷积历史为 `[1,3,H,D,K-1]`；MLA 潜空间状态为 `[1,S,kv_rank+shared_dim]`，输出长度为 S+1。上述是逻辑维度，物理 shape、dtype、padding、分页及容量在缺少完整证据时保留未知。跨步输入输出具有不同 Tensor ID，可引用同一逻辑 storage ID，不代表已证明原地更新或峰值容量。

## 首批计数与汇总口径

A 批仅对 dense MLP 的三个投影与 LM head 使用已采纳的 `F-MATMUL-1`：MAC=`mkn`，FLOPs=`2mkn`；B 批将同一公式用于新增普通投影，不包括批注意力与动态专家乘法。输出为逻辑稠密浮点工作量，未核验的计算/累加精度继续未知；不是某精度的硬件执行指令数。每个矩阵乘都保留输入、逻辑权重与输出 Tensor，不能以算出的 FLOPs 推断实际字节量。

叶节点缺失计数或未展开时，其指标为未知；父节点只汇总直接子节点的指标，不重复累加已包含的后代。任何未知子项使父总值为 null，可另列 `known_subtotal`。该小计仅来自已实现矩阵乘，不能称为全模型 FLOPs。计算/累加精度未知的项不归入 BF16/FP32 桶。全部容量、读写、峰值工作区和速率需求暂不填模型数值。

CSV 是同一 Artifact 的节点及已报告计数投影，保留稳定 ID、父节点、层号、支持状态、指标状态、未知原因、公式及证据；空值不写成零。JSON 保留完整 Tensor、状态与快照信息。两者不是独立计算引擎。

## 开发入口与验收

新增开发命令 `build-kimi3`，接收与 `scenario` 相同的速率/历史/来源参数及可选 `--manifest`；`--output` 指定 Artifact JSON，`--nodes-csv` 指定节点 CSV。退出码 0 表示本次部分产物生成成功，不表示完整模型通过验收；不覆盖不同内容的旧文件。`validate` 仍只做结构检查。

首批测试覆盖固定来源摘要、路径与缺失文件、场景交叉校验、真实层规则、AttnRes 跨层依赖、状态长度变化、未知精度、矩阵乘独立计数、缺口向上汇总和 JSON/CSV 可重复。合成小配置仅用于隔离测试，不能写入官方来源目录或冒充模型结果。

2026-11-30 首批验证：`make preflight` 通过，194 个测试通过（新增 36 个），ruff/mypy、311 项来源哈希和 695 项元数据检查通过。真实固定快照生成 93 个层实例、1042 个层级节点、906 个 Tensor；376 个未展开区域显式保留。JSON 重读通过，重复构建的 JSON/CSV 逐字节一致，导出的 schema 与 M1 原有文件逐字节一致。所有检查仅覆盖上述部分分析范围，不是 M2 B/C 或模型完整语义验收。

2026-12-01 B 批验证：`make preflight` 的来源/元数据核验通过，补充边界测试后的 `make check` 最终为 224 个测试通过，ruff/mypy 通过。真实图包含 93 层、18392 个层级节点（16195 个算子）、18954 个 Tensor、18004 个逻辑 storage；511 个细粒度缺口保留为 `unsupported`。产物在 `outputs/m2b/`，JSON 为 106010707 B；重复构建 JSON/CSV 一致，JSON 结构回读与规范化导出逐字节一致，schema 与 M1 文件逐字节一致。

上述数学测试通过不关闭 B 的精度/外部依赖缺口。已知普通投影小计为 55251730432 MAC、110503460864 FLOPs，根节点完整值仍为 null，不能以此报告全模型工作量或硬件需求。

## 后续技术关口

以下方案已于 2026-12-01 获用户采纳，后续按此执行，无须就同一方案重复征求确认。此处确认的是核验方法与实施分工，不代表算子语义、精度/存储格式或数值结果已经核验通过。

- M0-03：逐模块核验固定执行路径与外部算子的数学语义，不能把占位区域标为已完成。
- M0-04：核验每类 Tensor 的存储/计算/累加格式，接入权重头部、A_log 存储与逻辑 shape 差异、量化 scale/packing 和物化条件。
- M0-05：为所有算子补独立 golden；峰值容量需生命周期证据，逻辑流量不可命名为 HBM 流量。
- M0-06 的 kernel/collective 条件映射按 M4 推进。现有 `runtime_bindings` 可暂为空，不补造运行记录。

M2 B 继续按上述缺口核验，C 尚待全量实施；未知字段及不完整标记继续保留。上述技术核验及 M2 B/C 未完成前，不关闭 M0 或宣布 M2 全量验收。后续需要扩展契约时，先说明字段和版本变化并评审，本次方案采纳不等于批准契约变更。
