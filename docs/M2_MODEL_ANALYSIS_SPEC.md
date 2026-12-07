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

已实现 A；2026-12-01 推进 B 的主要逻辑路径展开，并按用户要求启动 C 首批资源核算。`semantic_coverage=not_verified`、`analysis.completeness=partial` 保留；其 `model_analysis` 用途只区别于合成测试，不是完整支持声明。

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

## M2 C 首批资源核算规格

2026-12-01 启动 C，首批交付逻辑操作计数、显式访问计划的读写核算和驻留 storage 去重汇总。沿用 M1 契约，不将 checkpoint 字节数写成运行时容量，不添加新的指标名称。完整权重元数据绑定、运行格式、实际物化与临时峰值核验仍是后续关口；本批不是 C 或 M2 全量验收。

### 逻辑操作次数

公式版本为 `m2-resource-1`。算子构造时记录内部有序操作数、收缩索引及归约轴，分析器交叉核对 IR 的 shape 和数据边；这些是内部实现元数据，不新增序列化字段。禁止解析节点中文标签来选择公式。`N` 为输入元素数，`G` 为归约输出元素数，`O` 为普通输出元素数。

| 规则 | 计数 | 条件 |
| --- | --- | --- |
| F-C-CONTRACT-1 | MAC 为收缩表达式各独立索引维度之积；FLOPs 为两倍 MAC | 普通投影、MLA 四类乘法、动态专家乘法、KDA state matvec；核对所有索引维度及输出，不另乘层数或 top-k |
| F-C-ELEMENT-1 | 加、减、乘、除、标量缩放各 `O` FLOPs，MAC=0 | 广播结果须与输出一致；平方是一次乘法；外积逐项乘，不另计 MAC；常量为 1 也不擅自优化掉逻辑节点 |
| F-C-REDUCE-1 | sum 为 `N-G` FLOPs，mean 为 `N-G` 次加与 `G` 次除 | 轴须显式给出，核对 keepdim/去轴后的 shape；不是按某 kernel 的 padding/reduction 指令计数 |
| F-C-SPECIAL-1 | exp、tanh、sigmoid、rsqrt 各 `O` 次；cast 为 `O` 个逻辑转换请求 | 单列 `special_operations`，不折算为普通 FLOPs；cast 不代表实际发生同样数量的机器转换指令 |
| F-C-COMPARE-1 | reduce_max、greedy argmax 为 `N-G` 次逻辑比较 | top-k 的比较算法尚未核验，次数未知，不套排序复杂度公式；比较不是 FLOPs |
| F-C-INTEGER-1 | 显式长度加一等整数操作按输出元素计次 | 放在该叶节点的 `special_operations`，不计入 FLOPs；不推断隐含地址运算次数 |
| F-C-MOVE-1 | reshape、权重视图、identity、slice、stack、concat、查表/分发/状态写入的浮点运算为 0 | 仅指显式逻辑浮点算术；数据移动量另算，不能由 0 FLOPs 推出 0 字节或 0 延迟。加载期权重视图不计每 token GEMM |

未知 eps 不改变已明确存在的一次标量加法计数，可以在显式参数无关规则下报告该计数，同时保留节点 `unsupported`。未展开的格式/输出/寻址边界仍传播未知，不能因为 shape 已知就当作 identity。

`special_operations` 在叶节点按算子种类解释；本版本对该指标采用稀疏输出，只生成非零或未知叶节点行，已确认无特殊运算的叶节点不生成该行。现有契约没有独立的运算类别字段，因此不把异种特殊函数、整数、比较次数合并为父节点的硬件需求，父级分类汇总暂标未知。MAC/FLOPs 本批仍报告未分精度的逻辑量，不能仅从输出 FP32 标记推导输入/累加精度桶。若以后需要新增分类字段，须另行评审契约。

F-C-ROLLUP-1 按直接子节点汇总可相加的指标，不再累加所有后代；任一未知子项使总量为 null，可保留已知小计。F-C-UNKNOWN 表示本批尚无适用规则，不是零工作量。

### 容量与读写

- F-C-STORAGE-1：显式非量化、无 padding、连续布局的容量为元素数乘字节宽度。独立辅助公式支持最后一维整组、每行及 scale 整字节对齐的量化存储：`元素数 × value_bits/8 + 元素数/group_elements × scale_bits/8`；不含未指定的 padding/zero-point，不推定其即为运行时格式。
- F-C-RESIDENT-1：节点及后代所引用的 `weight`、`persistent_state` storage 按 ID 集合并集计一次 `resident_capacity`。不同节点可引用同一份容量，父级不能直接相加；其他存储类别不混入该驻留指标。每个 storage 的已知值必须已有独立格式/布局证据。
- `activation`、`workspace`、`input_output` 保留各自 storage 及容量状态。驻留指标不包含这些类别的峰值，也不是硬件最低总容量；没有生命周期/调度证据时不能输出临时峰值。
- F-C-TRAFFIC-1：只有明确列出的逻辑访问计划才计数；每次读写给定 Tensor、字节量、策略和依据，读写分别相加。同一 storage 的多次访问不能容量式去重；图边不额外收费。未知访问使对应方向总值为空，可保留已知小计。
- 对 MLA cache 追加与状态写回、动态专家 gather 与实际矩阵读取等，必须先确定是否物化、读写边界及是否重复描述同一动作，再注册访问计划。本批真实模型不自动注册“每条边完整读写一次”的策略，逻辑读写继续显式未知，不标为 HBM 流量。

### 本批测试与交付边界

新增测试独立枚举矩阵/归约次数，验证实际构造图的参数、S=0/上限、动态专家维度、整数/特殊操作分类、参数无关计数、未知传播、容量跨分支去重及重复访问不去重。真实产物使用 `outputs/m2c/`，不覆盖 A/B；检查 JSON/CSV 一致、重复构建和规范化回读，并核对 schema 未变化。新增指标后的文件大小必须显式检查，保留有界读取，不截断图。

本批验证：新增 43 个用例后共 267 个测试通过，ruff/mypy 通过；311 项来源哈希、695 项元数据检查通过。真实 S=4096 产物含 98563 行指标，JSON 为 167400153 B（约 160 MiB），CLI 输入上限调整为 256 MiB。JSON/CSV 重复构建、逐行数值核对及 JSON 规范化回读一致，schema 与 M1 一致。

根节点 MAC/FLOPs 完整值仍为 null；已知小计分别为 114661310464 MAC、229826999403 FLOPs。矩阵乘小计另以普通投影、69 层递推、24 层 MLA 与 92 层激活专家闭式公式复核。真实容量和逻辑读写仍未知，B 的 511 个细粒度 unsupported 位置保留；不能把首批规则测试通过称作 C 全量验收。

## M2 C 第二批权重元数据与存储核验

本批接入固定收据中的权重索引及全部分片头部，按名称、shape、dtype、offset 字节数和分片归属核验，建立 checkpoint 权重到逻辑 Tensor 的显式映射。只读取头部，不读取权重 payload。索引与头部文件哈希进入已有快照清单；头部摘要不是完整 safetensors 文件摘要。

- F-C-CKPT-1：checkpoint Tensor 字节数为 `end_offset-start_offset`，并与存储 shape 元素数乘容器字节宽度独立核对；分片 offset 不得重叠或留洞，全部条目与索引一致。文件头、索引、视觉分支不计入文本权重 payload。
- F-C-BIND-1：普通线性权重从 checkpoint `[out,in]` 映射到逻辑 `[in,out]`；Norm/打分向量、Q/K/V 卷积合并、MLA kv_b 视图和专家 bank 使用分别审阅的转换。核验 shape，而不是仅凭元素数相等认定映射。
- 专家 bank 逐一核对全部专家的 w1/w3/w2 packed 与 scale：4 bit 数值、32 元素一组、8 bit scale；U8 是容器。全部专家的 checkpoint 容量与动态 top-k 工作集不混用，不据此证明运行时重排或激活格式。
- 第 0 层 pre-attention 没有历史块，打分 Norm/投影权重虽在 checkpoint 中，但本步不参与该路径；报告为未使用的已识别参数，不补造算子。非文本分支独立列为范围外。其他缺失或未映射项显式列出，冲突 shape/格式拒绝。
- checkpoint 信息附在现有 `evidence` 中，并由开发审计脚本导出 JSON/CSV 对账；不新增产品指标或改变 `stored_shape`、`storage_dtype` 的运行时含义。只有运行格式有明确源码依据时才填写这些字段和 `Storage.capacity`。
- F-C-RUNTIME-WEIGHT-1：固定 NVIDIA vLLM 路径的 A_log、dt_bias 和路由 correction bias 显式分配 FP32；在现有未分片逻辑范围内按对应参数 shape × 4 B 计容量。A_log 保留 checkpoint 128 与运行时 96 的差异。该局部结果不包含副本、分布式复制、分配器开销或其他参数；整体仍为不完整。
- 普通投影的融合/padding、卷积额外副本、MLA 权重重排、专家后端布局及 cache/state 格式尚未闭合时保持未知；计算 FP32 不等于存储 FP32。本批不自动注册数据流每条边的访问次数，不交付真实流量或临时峰值。

产物使用 `outputs/m2c2/`，保留此前 A/B/C 结果。验收包括来源篡改/缺失/路径拒绝、独立小尺寸映射与字节测试、真实 checkpoint 分类对账、未知传播及容量共享去重、JSON/CSV 确定性与 schema 不变。开发审计报告不是新增冻结的产品契约；M2 的全部语义、精度和存储核验仍按后续关口推进。

本批实施结果：296 个测试通过（新增 29 个），ruff/mypy 通过；311 个来源哈希及 695 项 M0 审计通过。产品快照清单包含 101 个模型资料文件（4 个配置/实现、索引及 96 个头部）和 8 个运行时文件。2596 个逻辑权重全部映射；文本 checkpoint 条目 497052 个、1559965606912 B，与 M0 对账一致，无未映射文本权重。第 0 层两个未使用打分参数合计 28672 B，另行保留，不能从“本步不访问”推断“不驻留”。

230 个显式 FP32 参数 storage 的运行时容量小计为 3747712 B，来自 `69 × (96 + 96×128) × 4 + 92 × 896 × 4`；其余容量继续未知，根节点总值仍为 null。全部专家 packed 为 1361370415104 B，scale 为 85085650944 B，二者仅是 checkpoint 分类值。MLA 两个权重视图共享同一逻辑 storage，不据此保证实际实现无副本。MAC/FLOPs 已知小计和 511 个 unsupported 位置保持不变。

真实 JSON 为 170497373 B（约 163 MiB），节点 CSV 含 98563 行指标，开发审计 JSON/CSV 含 2598 条映射/未使用参数记录；均重复导出一致、逐项核对一致。JSON 规范化回读及 schema 与 M1 对照均逐字节一致。未下载权重 payload、执行模型或上游代码；未开展图形验收。

## M2 C 第三批运行时布局、物化与访问计划

本批继续使用固定 NVIDIA vLLM 证据，不修改 Scenario、产品 schema 或运行时默认值。将已核验的无条件事实、带条件的布局/访问计划和仍未知的物化分开。开发审计 JSON/CSV 是可追溯辅助报告，不是新的冻结接口；产物使用 `outputs/m2c3/`。

- F-C-CONV-BASE-1：KDA `conv1d` 显式使用 FP32，合并参数为 `[3HD,1,W]`；在 C2 未分片逻辑范围内，基本参数容量为 `3HDW×4 B`。仅在三个 checkpoint 分量均已核验时落盘该容量。不能将其与可选 Decode 副本混为一份。
- KDA `decode_conv1d_weight=[3,W,local_HD]` 和 `decode_norm_weight=[D]` 在 `decode_backend != triton OR spec_decode_backend == flashinfer` 时额外分配；不覆盖原参数。是否分配取决于启动配置，不由本步是否 speculative 推断。两份潜在副本各保留独立未知 storage，并归属对应模块；报告列出条件成立时的未分片 FP32 payload，不能直接加进已知容量。加载时重排/转型与逐 token 读取分开。
- F-C-MANDATORY-READ-1：真实图先接入 KDA 卷积权重、A_log、dt_bias 的必要逻辑参数 payload，每个单请求 Decode 步按一份消费计数，分别归属唯一逻辑消费节点；卷积基础参数与可选副本是二选一的消费来源，不能两份都读。该口径是去除 kernel 分块重复加载的逻辑 payload，不是 `tl.load` 次数、物理指令流量或 HBM 流量。其他输入/中间输出的物化和额外访问尚未闭合时显式列为未知，读/写总值不能因存在已知小计而变为已知。
- F-C-LOAD-ONLY-1：MLA `process_weights_after_loading` 生成 W_UK/W_UV；对应两个权重视图算子的逐 token 读写为 0。此规则不免除 q_absorb/v_expand 的权重读取，不证明两份物理权重共享内存，也不免除加载期成本。
- 条件化 KDA Triton packed recurrence 计划：限定 TP=1、B=1、纯单步非投机 Decode、有效正 state slot，覆盖 packed QKV、raw gate/beta、A_log/dt_bias、state 与 slot index 的输入，及 output/state 两项输出。区域内 L2 norm、gate、decay、outer/update 不各分配矩阵，也不重复收费。每个边界 payload 只计一次，Triton V 维分块的重复加载不在此逻辑口径中。激活/state/index 字节宽度不指定时保留未知；计划不因源码存在就自动应用到默认场景。
- KDA convolution 的 `x.to(conv_state.dtype)` 仅在格式不同等条件下才产生新缓冲区；Triton 路径存在 packed_conv_out，融合 CUDA/FlashInfer 路径不同。输出 norm 的原地/非原地实现也保留条件，不统一认作零拷贝。
- 状态布局报告区分每 slot 与全池：KDA recurrent 为 `[pool,local_H,D,D]`，conv 为 DS/SD 两种方向，依赖 dtype、TP、pool 大小与启动设置；MLA 为分页潜空间 cache，追加只写当前 token，不能当作复制 S+1 个 token。cache/query 融合转换与 `fp8_ds_mla` 的特殊格式单独标条件；本批不默认 BF16，也不将 576 元素机械乘字节宽度覆盖所有格式。
- SiTU CUDA 融合/原生分解、AttnRes 融合与 prefix/block 写入、MoE 专家重排/padding/路由缓冲区的条件记录到审计报告；未闭合的区域不自动发放“无物化/零访问”的结论。临时峰值、完整状态池和完整真实访问仍非本批完成项。

验证要求：独立小尺寸字节核算、条件计划未激活、缺失权重传播、额外副本容量未知且不漏归属、加载期视图零流量但消费非零假设不被引入、重复调用无重复 storage/evidence、真实 JSON/CSV 与回读确定性、schema 不变。

2026-12-02 本批自动验证：新增 18 项用例，完整 `make preflight` 共 314 项测试通过；ruff/mypy、311 个来源哈希和 695 项 M0 检查通过。真实结果包含 858 条布局记录、255 个已接入访问计划、69 个未选择的条件区域、138 个未知副本 storage。图仍含 18392 个节点、18954 个 Tensor、511 个 unsupported 位置；算子/数学计数未因物化审计改变。

已知参数容量小计增至 44445568 B，其中新增卷积基本参数为 `69×3×96×128×4×4=40697856 B`；KDA 必要参数读取已知小计为 44115840 B，按上述逻辑 payload 口径，不含 kernel 分块重复加载。二者完整总值仍为 null，完整写入也未知。MAC/FLOPs 已知小计仍为 114661310464 / 229826999403。产品 JSON 为 171445506 B，98563 行节点指标与 CSV 逐项核对一致；重复构建、规范化回读和 schema 对照通过。条件审计 CSV 的 1182 行可无损还原对应 JSON 记录，未把条件计划混入数值结果；未开展图形验收。

## M2 C 第四批配置与独立 KDA 核验

2026-12-02，用户整组采纳运行时基线 R01～R13。实施细则见 [运行时基线配置与 KDA 核验规格](M2_RUNTIME_BASELINE_SPEC.md)。先交付版本化开发 profile、严格组合校验及独立 JSON/CSV：分别核验 BF16 卷积状态与 FP32 递推状态的有效 payload、关闭指定两类副本的分配条件，并补 recurrence 的 state/参数边界小计。

开发入口 `scripts/audit_kimi3_baseline.py`，新产物 `outputs/m2c4/`。报告的 selected 只在开发审计中生效，不改变旧 `Scenario`、产品 CLI、schema、IR 或 AnalysisResult。状态池/临时峰值及未闭合的激活/index 格式继续未知；报告不能与 C3 参数小计叠加。产品新 plan/条件和容量范围表达按下述已采纳接入规格实施，M2 继续 partial。

2026-12-06：用户已整组采纳 [运行时基线产品接入规格](M2_RUNTIME_INTEGRATION_SPEC.md) 的 RI-D01～D06 并授权执行下一步。配置与兼容层已完成：显式新 plan/profile、严格条件及同次读取哈希校验、新计划 11 份运行时来源，产物在 `outputs/m2c5/configuration/`。525 项测试与完整预检通过；旧 C3、C4 和 M3 导出字节不变，新旧图资源数值相同。状态/副本与递推访问尚未接入，第一步仍用 `m2-resource-1` 并明确部分分析范围；下一步为状态与副本，不覆盖当前产物。RI-A01～A12 整体及新图浏览器/人工验收未完成。

2026-12-06 后续：用户要求执行第二步“状态与副本”，由 `runtime_state.py` 接入，最终产物在 `outputs/m2c5/state_copies/final/`。状态 active slot 的 BF16/FP32 格式及布局已登记，138 个状态 storage 仍为 incomplete/null，有效 payload 小计合计 449372160 B；138 个额外副本保留模块归属并记条件 known 0。新计划按 `m2-resource-2-kda-baseline` 核算，父级按 storage 并集去重并注明范围；逻辑读写不从容量推导，仍沿用 C3。第三步融合访问替换/去重尚未实施；技术核验及当前 RI 范围见接入规格，不关闭 M2。

2026-12-07：第三步“区域访问与导出”实现及自动化技术回归完成。`kda_access.py` / `access_regions.py` 核验区域及真实边界，替换旧参数计划、唯一计费并包含 sibling 状态写回；69 层融合区域读/写已知小计为 437528448 / 434110464 B，根小计为 478226304 / 434110464 B，完整值仍未知。状态容量沿用第二步，数学计数和语义结构不变；未填写激活/index 精度、完整池或区域外物化。新产物在 `outputs/m2c5/fused_access/`；599 项测试、来源/M0、确定性、旧路径兼容和双浏览器离线回归通过。RI-A12 人工审阅仍待签核，具体审阅对象和哈希见[接入规格](M2_RUNTIME_INTEGRATION_SPEC.md#第三步实施与验证记录)；M2 全量、M4/M5 及 HTTP 状态不变。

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

运行时配置见 [运行时分析基线建议表](M2_RUNTIME_BASELINE_PROPOSAL.md)。该表 R01～R13 已于 2026-12-02 获用户全部采纳，无须重新确认；先以 C4 独立配置/审计实施，不静默改变原产品默认条件。Q01～Q05 技术核验继续保留；2026-12-06 已采纳的 RI-D01～D06 覆盖首批 KDA 产品接入设计，额外契约变更仍须另行评审。

以下方案已于 2026-12-01 获用户采纳，后续按此执行，无须就同一方案重复征求确认。此处确认的是核验方法与实施分工，不代表算子语义、精度/存储格式或数值结果已经核验通过。

- M0-03：逐模块核验固定执行路径与外部算子的数学语义，不能把占位区域标为已完成。
- M0-04：核验每类 Tensor 的存储/计算/累加格式，接入权重头部、A_log 存储与逻辑 shape 差异、量化 scale/packing 和物化条件。
- M0-05：为所有算子补独立 golden；峰值容量需生命周期证据，逻辑流量不可命名为 HBM 流量。
- M0-06 的 kernel/collective 条件映射按 M4 推进。现有 `runtime_bindings` 可暂为空，不补造运行记录。

M2 B 继续按上述缺口核验，C 已启动首批资源核算、尚待全量实施；未知字段及不完整标记继续保留。上述技术核验及 M2 B/C 未完成前，不关闭 M0 或宣布 M2 全量验收。后续需要扩展契约时，先说明字段和版本变化并评审，本次方案采纳不等于批准契约变更。
