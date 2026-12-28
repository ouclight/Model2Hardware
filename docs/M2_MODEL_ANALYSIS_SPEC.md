# M2 KIMI 3 Decode 模型分析实施规格

## M2 收尾执行清单（2026-12-14）

用户已采纳按产品缺口推进的建议。本节是 C22 之后的工作入口，历史批次记录保留原状；采纳实施顺序不代表技术关口已通过，也不授权新增后端选择或接口变更。当前 A 已实现，B/C 部分完成；C5 首批 KDA 产品接入已验收，C6～C22 主要是独立证据审计，不能直接累加到产品指标。

本清单为文档级工作项，不新增 schema 状态。每项分别记录证据、产品接入、验收三个环节；“部分证据”不等于“已具备接入条件”。以下编号不表示独立开发轮数，也不据此估算完成百分比。

### 剩余项与关闭标准

| ID / 优先级 | 范围与现有依据 | 当前阶段与缺口 | 关闭标准 / 交付物 |
| --- | --- | --- | --- |
| M2-F01 / P0 | MoE 与跨层精度；C8～C22，Q02/Q04/Q05 | 单条相容路径的条件类型表已由 F02 接入前提校验，显式 v8 继承。该案例 AttnRes 参数存储类型 187/187，原基线仍为 95/187。F09-C 已核实 92 个 MoE 合并出口的条件 BF16 类型与独立物化，显式 v10 已接入，v9 存储字段仍未知 | 在同一组相容条件下建立输入→down→专家 prepare/compute/finalize→Norm/up→shared+routed→AttnRes 的生产端类型表，区分存储/计算/累加；记录必要依赖版本与未覆盖分支，独立测试输入前提和冲突条件。形成可接入结论，不能仅复用消费者 BF16 指针或 checkpoint 类型 |
| M2-F02 / P0 | KDA 卷积与索引产品接入，依据 C6～C9、F01 | 显式 v2 范围已关闭 | [技术与人工审阅通过](M2_F02_CONVOLUTION_SPEC.md#8-f02-c-技术验收与人工审阅) |
| M2-F03 / P1 | MLA 主路径；B、C2/C3/C9，Q01/Q03/Q05 | [F03-A、B](M2_F03_MLA_SPEC.md) 已核验 24 层和 Triton 条件读写、分页、加载及 FlashInfer 部分条件，v3 显式选择 Triton MLA | [F03-C04](M2_F03C_INTEGRATION_SPEC.md) 有效 KV、调用边界及吸收投影已接入，三场景离线核验通过，基准报告人工审阅通过，显式 v3 范围关闭 |
| M2-F04 / P1 | Norm、路由与输出语义；B、C9/C10/C17，Q04 | [F04-A/B/C](M2_F04_SEMANTICS_SPEC.md) 已核验 69 层门控 Norm 及 92 层单组模块化路由条件。C 已核验普通输出链与两级 greedy 条件 | 对固定 Decode/greedy 边界建立公式、类型、数据移动与独立 golden；覆盖边界值，固定必要依赖来源；不能从 HF 默认值或同名实现代填。融合与回退路由不可混用，[I02 门控 Norm、I03 单组路由和 I04 输出链已接入](M2_F04_INTEGRATION_SPEC.md)，I05 技术及人工审阅通过，显式 v4 范围内关闭 |
| M2-F05 / P1 | 全模型权重运行格式；C2/C3/C11 与专家审计，Q02/Q05 | [F05-A～C](M2_F05_WEIGHT_LAYOUT_SPEC.md) 已独立核对基础参数、条件副本、每步必要读取与旧计划去重。额外副本及完整访存仍未知，[F05-D](M2_F05_INTEGRATION_SPEC.md) 已采纳，显式 v5 [I04](M2_F05_INTEGRATION_SPEC.md#10-i04-每步必要权重读取核验) 已计基础容量和必要权重读取，[I05](M2_F05_INTEGRATION_SPEC.md#11-i05-离线交付与人工审阅) 离线技术核验及基准 HTML 人工审阅通过，显式 v5 范围内关闭 | 按真实参数类别建立 checkpoint→加载转换→runtime storage 对账；覆盖普通投影、专家 bank、scale、Embedding/LM head 等，区分驻留全 bank 与每步选中权重读取；唯一 storage 容量及条件副本进入产品，不能用 checkpoint 字节替代 |
| M2-F06 / P1 | cache/state 与 Decode 元数据；C5/C7，Q03 | [F06-A](M2_F06_CACHE_STATE_SPEC.md) 已核对 v5 的 162 个状态存储和 MLA 条件页尾。[F06-B](M2_F06_CACHE_STATE_SPEC.md#6-f06-b-核验结果) 已核验等页条件分组、块内填充和池内 null block，实际池规模未知。[F06-C](M2_F06_CACHE_STATE_SPEC.md#8-f06-c-静态证据与结果) 已对账条件状态迁移与有效行寻址，完整元数据流量未知。[F06-D](M2_F06_INTEGRATION_SPEC.md) 五项已采纳。[I02](M2_F06_INTEGRATION_SPEC.md#8-i02-请求块余量) 已在显式 v6 接入三项请求块余量。[I03](M2_F06_INTEGRATION_SPEC.md#9-i03-有效行寻址生产端) 已计生产端 14 项动态字段。[I04](M2_F06_INTEGRATION_SPEC.md#10-i04-mla-寻址消费端) 已计 24 层页号和长度读取。[I05](M2_F06_INTEGRATION_SPEC.md#11-i05-离线交付与人工审阅) 技术核验及基准报告 4c8bf3cb 人工审阅通过，F06 在显式 v6 范围内关闭 | 对齐 hybrid 管理器与选定路径要求，分别列有效 payload、分配容量及必要元数据读写。未指定池规模不得产生固定完整池数值；若需新增输入/符号表达，先评审，不能用默认页大小或活动容量冒充全池 |
| M2-F07 / P1 | 激活、工作区与访问计划；C3/C5/C20～C22，Q05 | [F07-A](M2_F07_ACTIVATION_SPEC.md) 已核验 v6 逻辑存活区间及单次 MLA 三缓冲区样例。F07-B 已核对 187 次 AttnRes 调用的跨层归属。F07-C 已核对 92 层 MoE 条件激活读写与 Marlin 缓冲复用。F07-D 已核对 69 层 KDA 合并投影与递推复制。F07-E 已核对 24 层 NoPE MLA 投影、门控与分片工作区。F07-F 已核对其余 29 个算子，全部 16,195 个算子分区无重漏。F07-G 已核对 374 条交接和 186 个内部事件，MLA 按分投影核算。实际全局峰值仍未知。[产品接入规格](M2_F07_INTEGRATION_SPEC.md) D01～D05 已采纳，I04 两案已接入跨层、首尾、MoE 和 Attention，累计变更 1878 / 1902 个叶。I05 六份离线报告技术核验通过，融合基准 116008df 人工审阅通过，F07 在显式 v7 范围内关闭 | 按模块定义物化区域、边界读写与唯一收费叶节点；NoOP 不视为零复制，融合内部零需有条件依据。建立同时存活区间及峰值规则，别名去重，独立小例验证；逻辑流量不命名为 HBM 流量 |
| M2-F08 / P2 | 全算子计数与覆盖；B/C、M0-03～05 | [F08-A 覆盖清单](M2_F08_OPERATOR_COVERAGE_SPEC.md) 已核对两案各四场景，16195 个叶、44 种算子、45 个规则分组。349 个未支持叶和 92 个 Top-K 比较计数未知。[F08-B](M2_F08_OPERATOR_COVERAGE_SPEC.md#5-f08-b) 已核对 276 对专家格式和投影的条件精度及已计费用，未接入产品。[F08-C](M2_F08_OPERATOR_COVERAGE_SPEC.md#6-f08-c) 已核验 48 个同型格式叶及 24 个缓存读小计。[F08-D](M2_F08_OPERATOR_COVERAGE_SPEC.md#7-f08-d) 已核对 93 条控制边与 224 条元数据字段记录。[F08-E](M2_F08_OPERATOR_COVERAGE_SPEC.md#8-f08-e) 已核对 50 个小尺寸样例及 92 个 Top-K 条件计数。[F08-F 接入规格](M2_F08_INTEGRATION_SPEC.md) D01～D05 已采纳。[I02](M2_F08_INTEGRATION_SPEC.md#8-i02-专家格式与投影精度) 显式 v8 已接入 276 对专家格式与投影精度，[I03](M2_F08_INTEGRATION_SPEC.md#9-i03-mla-同型透传与寻址) 已接入 48 个同型格式叶，剩余 24 个 cache_read 和 1 个 addressing 未支持。[I04](M2_F08_INTEGRATION_SPEC.md#10-i04-top-k-与整图覆盖) 已核验 92 个 Top-K 及整图，特殊操作仍有 25 个未知叶。[I05](M2_F08_INTEGRATION_SPEC.md#11-i05-离线验收) 离线技术核验及融合基准 1d4c8222 人工审阅通过，F08 在显式 v8 范围内关闭 | 从最终产品 IR 逐项导出节点/缺口→来源→公式→测试→接入状态清单；覆盖所有声明支持的主路径，不以模块名齐全代替算子齐全。每类公式有独立 golden，1 FMA=2 FLOPs，特殊操作沿既有口径，不将未知填零 |
| M2-F09 / P2 | 集成与 M2 审阅 | [F09-A 集成审阅记录](M2_F09_INTEGRATION_REVIEW.md) 已核对 F01～F08 证据、v8 对账与驻留去重。[F09-B 寻址审阅](M2_F09_ADDRESSING_REVIEW.md) 已核对 25 个占位的有效域、索引与既有费用。第 4 节已采纳，显式 v9 的 16195 个叶全部表征，融合基准图审通过。[F09-C 合并出口审阅](M2_F09_MERGE_REVIEW.md) 第 4 节已采纳，显式 v10 为 92 个合并结果补充存储信息，融合基准图审通过。[F09-D 收缩精度审阅](M2_F09_CONTRACTIONS_REVIEW.md) 已按 32 类核对全部收缩输出，显式 v11 已接入 184 个投影的条件存储，融合基准图审通过。[F09-E 剩余 FFN 投影](M2_F09_FFN_REVIEW.md) 显式 v12 已接入 279 个输出和 186 份条件存储。收缩输出存储类型未知 906 个，融合基准图审通过。[F09-F 缺口审阅](M2_F09_REMAINING_REVIEW.md) 已按 18 个算子族分类，460 个输出有条件 BF16 证据，显式 v13 已接入 276 个 KDA 投影，存储类型未知降到 630 个。融合基准图审通过。[F09-G 专家工作区核验](M2_F09_EXPERT_WORKSPACE_REVIEW.md) 已核对 184 个 Gate/Up 切片和 92 个带权 Down 写回边界。显式 v14 已接入 Gate/Up，存储类型未知剩 446 个，融合基准图审通过。[F09-H MLA 线性投影核验](M2_F09_MLA_LINEAR_REVIEW.md) 已在显式 v15 接入 120 个投影及 120 个视图，存储类型未知剩 326 个，融合基准图审通过。[F09-I MLA 批量矩阵乘核验](M2_F09_MLA_BMM_REVIEW.md) 显式 v16 已接入 48 个输出与 24 个 flatten 视图，存储类型未知剩 278 个，融合基准图审通过。[F09-J MLA 注意力核验](M2_F09_MLA_ATTENTION_REVIEW.md) 显式 v17 已区分 24 个内部 QK 和 24 个条件 BF16 的 PV 输出，存储类型未知剩 254 个，融合基准图审通过。[F09-K KDA 递推核验](M2_F09_KDA_RECURRENCE_REVIEW.md) 显式 v18 已为 138 个内部归约补充更新次序和写出说明，计费与未知数不变，融合基准图审通过。[F09-L 专家 Down 核验](M2_F09_EXPERT_DOWN_REVIEW.md) 已区分 92 层加权前内部结果、加权写回和归并目标，显式 v19 为 184 个加权和归并结果补充条件存储信息，融合基准图审通过。[F09-M 融合访存核验](M2_F09_FUSION_REVIEW.md) 已核对 372 次 AttnRes 和 SiTU 调用的读写归属，显式 v20 已补充融合内部说明与 372 个出口的有效容量，融合基准待图审。仍有精度、访问、峰值缺口，不能关闭 M2 | F01～F08 的证据/实现/测试可追溯，最终 JSON/CSV 重复生成及全字段对账、层级汇总与去重正确，旧默认兼容，完整 preflight 通过；提交明确范围与剩余限制的审阅记录。新 HTML 如交付须另行技术回归和人工图审，不继承 RI-A12 |

### F09-N～Q 最终收尾清单（2026-12-28 采纳）

限定 KIMI 3 固定快照、单请求单步文本 Decode 和已声明的相容运行时条件。v20 融合基准 b07b61ea 尚待独立人工图审。下列工作按证据与验收结果推进，不预设迭代次数。

| 阶段 | 交付与退出条件 | 当前状态 |
|---|---|---|
| F09-N 生命周期 | 串联跨层交接、最后使用、别名和复用，按相容事件列出临时容量及条件峰值，明确未建模对象和重叠假设 | [独立核验](M2_F09_LIFETIME_REVIEW.md)完成，待审阅。没有修改产品峰值 |
| F09-O 精度 | 以 1738 个收缩输出为起点，按路径分离存储、计算、累加和融合内部结果。对主要矩阵乘与归约给出可证条件、未知原因、影响及回归样例 | [独立核验](M2_F09_PRECISION_REVIEW.md)完成，待审阅。v20 三项未知仍为 254、1324、1462，集合相交。S=4096 时计算和累加未知分别涉及总 MAC 的 57.41% 和 57.60% |
| F09-P 资源对账 | 核对各层与全图算术、常驻权重、状态、临时对象和逻辑访问。按存储与计费归属交叉核对，验证历史长度、页边界、速率不变性，列出未计项和对硬件需求分析的影响 | [全模型对账](M2_F09_RESOURCE_REVIEW.md)技术核验完成，16 组共 1574704 行指标一致。已知小计与条件峰值分列，待人工审阅 |
| F09-Q 总验收 | 汇总 F01～F09 证据与限制、全量预检、历史兼容、JSON/CSV 往返与重复生成、报告回归及人工签核，逐条判断是否达到本节关闭标准 | [F09-Q 验收记录](M2_F09_FINAL_REVIEW.md)。技术核验与人工签核分开，v20 融合图和 N/O/P 限制及最终关闭范围待确认，M2 保持开放 |

关闭前必须核对所有语义算子及 MACs、FLOPs，主要计算与累加精度，权重、KV 和持久状态，主要临时容量与逻辑访问的唯一计费。逐项记录未知或不适用的证据、影响范围与评审结论。既定主路径上的关键缺口未解决或未经明确范围评审时保持开放。保留原始 partial、not_verified 与具体数值状态，禁止把未知项当作零或用条件峰值补全常驻容量。

实际 HBM 流量、寄存器或片上缓存实占、GPU Profiling 和穷举闭源库实现不作为关闭条件。Token/s 需求换算归 M4，时延仿真后续扩展。

### 实施顺序与研究边界

1. 第一批推进 F01，并准备 F02 接入规格。F01 先复用 C11～C22，列出真实 latent 线性/Norm 分派及必要专家路径的最小条件链；只继续追踪会阻断该链的外部依赖。F02 可先设计唯一计费与替换规则，但不得提前回填未满足前提的 dtype。
2. 条件充分且接入设计通过评审后实施 F02，将已核验证据转为产品结果；保留其他模块的未知与 partial 状态。若 F01 某分支暂不可证，明确受影响字段，不能拼接不同后端案例。
3. 推进 F03/F04，同时按其结论补 F05/F06；再完成 F07。各模块独立完成证据、接入与测试，不要求全部审计结束才首次接入。
4. F08 的覆盖台账随上述工作更新，最终以 F09 集中验收，不以 C 批次编号或测试数量替代验收。

只研究固定 KIMI 快照、既有单请求单步 Decode 场景所需的分析路径，不穷举 vLLM 所有硬件/后端。优先使用实现无关且前提明确的结论；必须选择具体 backend/provider 时先证明兼容，再提出选择及配置影响，不自动选值。已有 R01～R13、RI-D01～D06 不重选；不把 C13 的 batch-invariant 条件案例当作已选基线。

范围内未解决的算子或数值仍阻止相应完整支持声明；范围外分支可明确不支持，但不得未经评审缩小既定主路径来宣布 M2 完成。Q01 对应 F03，Q02 对应 F01/F05，Q03 对应 F03/F06，Q04 对应 F01/F04，Q05 对应 F01/F02/F03/F05/F07。M0-03～05 的验收证据汇总于 F08/F09。

### 完成声明与不包含项

M2 完成需要声明范围内主路径、精度与资源核算的独立验证及审阅，不要求 GPU 运行或 Profiling。未知传播的测试通过只证明保守行为正确，不证明全模型数值已知；部署池参数未指定、外部依赖未核验等仍要说明，不得静默抹去。

Token/s 需求换算与完整 kernel/collective 对照留 M4；Prefill、时延仿真、器件型号填充、本地 HTTP 服务不作为本清单新增前提。UI 不重算资源，当前产品 schema/profile/CLI、历史 JSON/CSV/HTML 与 previews 在本次清单整理中均不改动。后续产品接入可能改变新计划的数值，但应保持旧计划兼容，并明确新旧产物身份。

## F04 Norm、路由与输出语义（2026-12-23）

[F04-A 独立审计](M2_F04_SEMANTICS_SPEC.md) 对照 F03 v3 图核验 69 个 KDA 输出门控 RMSNorm。构造器默认 1e-5，CUDA 显式转发，native 直接使用，未使用底层 helper 默认值 1e-6。两条路径仅证明源码条件下的语义，实际 provider、加载后权重 dtype、编译后的物化和流量仍未知。历史 B 批次的 eps 证据缺口已补，旧产品仍将这些节点标为 unsupported。F03 已在显式 v3 范围内验收。

F04-B 完成 92 层非 MegaMoE、模块化 CUDA 的单组路由独立核验。两条路径均使用加偏置分数选择专家，按原分数取权。融合路径以较小索引打破有限同分，正常分母加 1e-20。回退路径直接除以和，截断并列不固定专家子集。独立审计不选择后端，v3 与历史 I01、I02 的 runtime_routing 保留 unsupported。

[F04-C 输出链](M2_F04_SEMANTICS_SPEC.md#6-f04-c-输出链的条件与结论) 已核对 9 个算子、两个权重头部及投影和比较计数。最终 Norm 在普通 compute_logits 内执行。无处理需求时可沿用 BF16 logits，采样加载时转 FP32。输出头覆盖、采样前处理复制和加载转型分别核算。局部并列规则依赖固定 Triton 参考，含 NaN 时不推断全局 ID。[F04 产品接入规格](M2_F04_INTEGRATION_SPEC.md)的 F04-D01～D05 已整组采纳。I01 增加显式 v4 条件，继承 v3 公式与支持状态。I02 在显式 v4 接入 69 层 KDA 门控 Norm。按原位输出与 FP32 rstd 写入核算，权重读取仍未知。I03 接入 92 层融合单组路由，每步新增逻辑读取 659456 B、写入 11776 B，偏置容量不重复计算。I04 接入最终 Norm、BF16 LM head、Logits 同址透传和两级 greedy，每步新增逻辑读取 357000 B、写入 343944 B。I05 已完成四场景复建和三份报告的双浏览器离线技术核验。用户已确认基准 HTML（SHA-256 前缀 `1190353f`）人工审阅通过，见[第 10 节](M2_F04_INTEGRATION_SPEC.md#10-i05-离线交付与人工审阅)。

## F03 潜空间 MLA（2026-12-22）

[F03-A 规格与核验](M2_F03_MLA_SPEC.md) 覆盖 24 层真实维度、KV 有效数据、吸收投影和两条候选实现的静态条件。第 6 节 F03-B 已核验分页、分组读取、分片工作区及冷加载视图。[F03-C 产品接入规格](M2_F03C_INTEGRATION_SPEC.md) 中的 F03-D01～D05 已获用户整组确认。C3 仅在显式 v3 下启用 m2-resource-5-mla-projection，保留 C2 有效 KV 和调用边界，追加每层两个投影叶及一份共享权重，合计 24 层 × 19 叶。旧计划不变。页表元数据、块大小、完整池和物理副本仍未知。C04 三场景数据与双浏览器离线核验通过。2026-12-23 用户确认第 9 节指定的基准 HTML（SHA-256 前缀 f5778497）人工审阅通过。

## F02 配置与区域计费（2026-12-21）

用户已整组采纳 [KDA 卷积与索引产品接入规格](M2_F02_CONVOLUTION_SPEC.md) 的 F02-D01～D05。F02-A 接入显式 v2 计划及条件清单。F02-B 以 `m2-resource-3-kda-conv` 核验逐层条件、替换卷积旧参数计划，计入同级写回与递推交界。固定输入下相较 C5 每步净增加逻辑读取 25,436,712 B、写入 20,348,928 B。全图仍为 partial，默认与 C5 原计划不迁移。F02-C 已于 2026-12-22 完成人工审阅。

## F01 第四批：逐层生产端类型表与接入条件（2026-12-21）

在 C5 的单请求 Decode Artifact 上复核 C10 的输入、共享分支和消费节点，结合 C11/C12 的加载与 Norm 权重核验、C13～C22 和前三批来源，按真实层号、参数名和节点 ID 连接。固定 K3 快照的第 0 层为 dense。第 1～92 层逐层检查，每层 13 个位置，最后一层连到 `final_attnres`。报告中的 `conditional_delta_dtype` 只对列明的组合成立。`baseline_delta_dtype` 保持 null。

### 同一条件下的存储类型

选取一个未启用的分析案例。沿用批准的单步场景，假设 CUDA SM100 家族、普通 BF16 加载、无在线量化或 autocast 覆盖、eager、非 batch-invariant、无 LoRA、无额外 hook、无自定义优先级和 OINK。还要求普通非 MegaMoE，MarlinExperts 本地 Standard 分支，合法连续的已重排权重和 scale、FP32 top-k 权重且不在输入端加权、目标缓冲区类型匹配、正常完成 finalize。全部 12 个附加前提见报告和 `PREMISES`，还须满足继承的来源条件。案例中的 true 表示假设，未探测机器或变更 profile。

| 生产位置 | 类型证据及边界 |
| --- | --- |
| pre_ffn、shared | C10 按层取得输入与共享输出的 BF16 条件证据。共享分支接收原始 hidden states |
| latent down / up | C11 普通 BF16 权重，F01 第二批固定 torch 2.14.0 原生二维 F.linear，7168 ↔ 3584，成功调用返回 BF16 |
| prepare | Marlin 对应 MXFP4 W4A16，激活量化类型为空。NoDPEPModular 的量化 helper 在此分支返回原激活 |
| 两次 GEMM 和 SiTU 目标 | modular 以原输入 dtype 分配工作区，Marlin 传入两次 GEMM 和激活的目标为 BF16。内部计算及累加未知 |
| moe_sum / finalize | 无 hook 的 Marlin 调用 moe_sum，C22 匹配标量类型条件下 FP32 累加并写回 BF16。正常 finalize 返回输入类型目标。无独立归约的 NoOP 仍可能复制 |
| latent Norm | native 与 vllm_c 在上述 eager 条件下均返回 BF16。方差计算类型未跨实现推广 |
| shared+routed → AttnRes | 两路 BF16 按普通同类型加法合并。只补对应调用的 delta，其他参数必须已闭合。不能从消费者指针推断生产类型 |

静态准入依据见固定 vLLM 的 `models/kimi_k3/nvidia/model.py` 386～436、550～578，`model_executor/layers/quantization/mxfp4.py` 648～685、1093～1118 和 `fused_moe/oracle/mxfp4.py` 756～819、850～856、1638～1652。K3 普通 CUDA 分支实际调用名称带 deepseek_v4 的共享选择函数，模型身份由固定 K3 配置确定。Marlin 允许 CUDA capability ≥ 7.5、SiTU、静态 MXFP4 和 Standard。排除双侧 FI NVLink 和 batch-invariance。模块化实现继承的路由、logits 类型和 hidden_dim 检查允许该组合。TP=1 下 3584 和 3072 分别满足 256 和 128 对齐。仍要求实际 packed 权重布局符合实现，具体重排与容量归 F05。未推断自动选择结果、安装可用性或数值等价。

### 编译路径与接入规则

固定 `pass_manager.py` 先运行适用的图变换和清理，再运行 IR lowering。`lowering_pass.py` 按节点的 fake 参数执行 dispatch，补齐默认参数，跟踪选中实现并替换。无 OINK、无用户覆盖的默认 Inductor 优先级仅含 native，匹配的 RMSNorm 替换函数保留输入 dtype。已被融合的节点不再适用此规则。未匹配时源码记录警告。最终生成代码、编译后的线性输出及 OINK 返回值均保留未知。

建议将本表用于 F02 条件评审。仅在所有前提得到表达且逐层生产证据完整时使用对应 BF16 结论。缺少条件、冲突、分支变化或证据不完整时保留未知。原运行基线未选专家和执行方式，不改旧 Artifact、产品 CLI、schema、资源指标或 UI。F01 条件证据已齐，默认配置下的全模型精度、部署可用性和 M2 整体验收仍未完成。

复现采用既有 C5 输入，输出到独立目录。正式报告为 `verified/`，`final/` 是开发期间首次试跑。CSV 的 context 行含完整来源，Python 回读可设置 `csv.field_size_limit(2**20)`。

```bash
.venv/bin/python scripts/audit_kimi3_f01.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2f01/table/verified/chain.json --csv outputs/m2f01/table/verified/chain.csv
```

第四批验收记录：完整 preflight 通过 1052 项测试、Ruff、格式、mypy 和 695/695 项 M0 检查。正式导出与重复导出字节一致，CSV 全字段回读通过。使用历史 C9/C10 独立核对 93 个 delta 消费者，无遗漏或重复。C5 JSON、CSV 和 RI-A12 HTML 哈希保持不变。

## F01 第三批：Norm 候选共同契约与 fake/执行边界（2026-12-15）

独立入口 `scripts/audit_kimi3_norm_path.py`，实现 `norm_path_analysis.py`，新报告目录 `outputs/m2f01/norm_path/final/`。复用 C13/C14 固定源码与收据，不下载、不执行上游，不改变旧审计结果或产品。

- 区分注册支持性、参数谓词和优先级。未知条件不是 false；native 接受所有参数并截断其后的候选，没有确定可用的前项则保留 native fallback。审计只模拟已注册内置 provider 的显式条件，不替用户选择配置。
- 在成功 eager 调用、无额外覆盖、BF16 输入且可达候选仅 native/vllm_c 时，即使具体 provider 未定，也能得到共同输出存储 BF16。vllm_c 的参数条件是 variance_size 无覆盖、weight 缺省或与输入同 dtype；不由此推导累加精度或整体调用有效性。
- 可达 OINK 的返回契约尚未知，不能因末尾存在 native fallback 就声明共同 BF16。新增候选集合测试穷举四个三态条件的 81 种组合，与全部布尔补全对照。
- `IrOp` 的 fake 默认直接调用 native，且可被覆盖；它与实际分派分离。注册检查相同 Tensor schema 不是 dtype 保证。这里的 `torch.compiler.is_compiling()` 只控制日志，不能据此断言编译执行选择 native。
- 本批不核验实际 Inductor lowering/图替换，也不把关闭编译作为已批准配置。编译或执行方式未知时不提供输出证明；默认 92 个 MoE 输出、AttnRes 历史 95/187 与 F01 未关闭状态保持。

复现：`.venv/bin/python scripts/audit_kimi3_norm_path.py --output outputs/m2f01/norm_path/final/norm.audit.json --csv outputs/m2f01/norm_path/final/norm.audit.csv`。

下一项仍限定固定版本的实际 IR lowering/图替换及必要专家准入；固定树已定位 `vllm/compilation/passes/ir/lowering_pass.py`，尚未采集/核验其实现，不能据路径存在宣称编译契约成立。eager 共同契约已经有条件收敛，不必为了存储类型证明强制选择 native 或重复枚举 Norm 后端。新增执行条件若需进入 profile，另行评审。

2026-12-18 收尾复核：中断前完整预检已通过 1018 项测试和 695/695 项 M0 核验，Ruff、格式与 mypy 均通过，见 `outputs/m2f01/norm_path/preflight.log`。恢复后重跑本批 13 项测试全部通过，重新导出的 `resumed/` 与 `final/`、`repeat/` 的 JSON/CSV 分别逐字节一致。C5 JSON、节点 CSV 与 RI-A12 HTML 的 SHA-256 保持不变。

## F01 第二批：普通 CUDA latent 投影（2026-12-14）

执行入口 `scripts/audit_kimi3_linear_path.py`，实现 `linear_path_analysis.py`；正式产物使用 `outputs/m2f01/ordinary_linear/final/`，不覆盖首批。本批固定依赖来源并扩展条件类型链，仍不选择实际部署或回填产品字段。

- 固定 KIMI 配置给出 hidden=7168、latent=3584；普通 ReplicatedLinear down/up 权重分别为 `[3584,7168]`、`[7168,3584]`。固定 skinny 计划表仅包含 SM121 的七类形状，两者均不命中；非 batch-invariant、普通 CUDA auto 未量化且无方法覆盖的条件下回退 `F.linear`。计划键经 AST 字面量提取，不导入或执行上游。
- vLLM 固定 CUDA 依赖声明明确 `torch==2.14.0`。官方 tag 解析到 `2b3ec34829036a65cd9d1398ea72a0167dc37470`，只保存 LICENSE、functional.py、Linear.cpp、LinearAlgebra.cpp 四份静态资料；不安装 PyTorch，不改项目依赖。PyTorch 原 LICENSE 的版权、再分发条件与免责声明原样保留，不能标为 vLLM 的 Apache-2.0。
- 原生 dense 二维、无 bias 路径为 `linear → matmul → mm`；`mm` meta 使用输入 `self.options()` 创建输出。匹配 BF16 权重、成功原生调用、无 autocast/tensor subclass/custom dispatch/compiled replacement 时，输出存储类型条件化为 BF16。仅证明目标存储，不推导 GEMM 累加精度、物理流量或 GPU 执行成功。
- 新的 `torch214_native_2d_bf16` 类型链案例不要求 batch-invariance，因此不再因该条件排除 Marlin；它仍不证明 Marlin/Humming 整体准入。六个组合中 native/vllm_c Norm 可组成四个条件化存储类型链，OINK 两个仍未知。既有 18 个案例及首批报告保持不变。
- 普通运行的实际编译/lowering、Norm provider、专家依赖与准入仍待核验。未把这组 no-override/native 条件加入产品 profile，默认 92 个 MoE 输出仍未知，F01 不关闭。

来源恢复/核验：`python -m model2hardware.linear_path_sources` 和 `python -m model2hardware.torch_linear_sources`，均使用 `.venv/bin/python`；默认离线，显式 `--fetch` 仅恢复固定清单。收据在 `evals/m2/linear_path_sources.json`、`evals/m2/torch_linear_sources.json`，包含 commit、URL、采集日期、字节数和 SHA-256/Git blob；已有 common/skinny 资料复用，白名单由 291 增至 296 项。旧来源收据与 repro 包不改。

```bash
.venv/bin/python scripts/audit_kimi3_linear_path.py \
  --output outputs/m2f01/ordinary_linear/final/linear.audit.json \
  --csv outputs/m2f01/ordinary_linear/final/linear.audit.csv
```

下一步只查会影响这条链的实际编译/Norm provider 与专家准入；本批消除的是明示原生路径下普通线性输出存储类型缺口，不代表默认运行时全部适用。

2026-12-15 收尾验证：最终完整 preflight 退出码 0，1005 项测试（354.05 s）、Ruff/143 文件格式、mypy/102 文件、695/695 项 M0 核验通过；日志 `outputs/m2f01/ordinary_linear/preflight-resumed.log`。中断前失败的 `preflight.log` 保留，不作为通过依据。针对性 52 项通过；final/repeat/resumed JSON/CSV 字节一致，首批类型链及 C5 产品产物不变。JSON SHA-256 `f12dc5a9698733a3581e83112e054c69d248141d0eac665672f1790e58eec0bc`，CSV `f51b39756e87a2790576b76ca50dda621343925def8844a2ec62d9ded420eaeb`。F01 仍未整体关闭。

## F01 首批：类型链组合与相容性关口（2026-12-14）

实现 `precision_chain.py`，独立开发入口 `scripts/audit_kimi3_precision_chain.py`。本批复用并校验既有固定来源，不下载外部依赖、不修改产品计划。报告引用 C14/C19～C22 的证据，并单独绑定普通 Linear apply、CUDA 分派及 batch-invariant 的分配/调用桥接行号和哈希。读取既有批准 profile，列出尚未表达的 batch-invariance、线性/Norm provider、依赖版本及无覆盖条件，不能把示例前提解释成 profile 已选。

### 本批结果与限制

- 18 个组合案例覆盖 auto CUDA / batch-invariant 线性、Marlin / HummingIndexed / BatchedHummingGrouped 专家及 native / vllm_c / OINK Norm；它们不是 18 个可部署配置，也不是模型层数。
- C13 的 batch-invariant BF16 线性案例与 Marlin 的不支持 batch-invariance 条件冲突；本批将该组合显式拒绝，不输出合并后的 BF16 类型结论。BatchedHummingGrouped 与本地 Standard prepare 格式冲突，同样拒绝。
- 在 BF16 输入/权重与 shared 输出、成功调用、无 autocast/在线覆盖、普通无 residual 的 TP=EP=1 路径前提下，batch-invariant + HummingIndexed + native/vllm_c 的**存储类型链**可条件化串通。专家设备/shape/量化/外部依赖准入尚未全部证明，因此 `admissible=null`、`selected=false`，不能证明该组合实际可执行。
- auto CUDA 可能经过 skinny 或 `F.linear` 回退；本批没有将 batch-invariant 的证明移植到普通路径。OINK、deferred finalize、未知输入或 shared 输出保持未知。Norm 方差 FP32 单列，不将其变成 GEMM 或专家累加精度。
- 未接入 92 层产品 dtype，也没有重新验收 187 次 AttnRes。默认 92 个 MoE 输出未知、历史 95/187 条件结论保持，`f01_complete=false`。本批完成的是组合检查基础设施，不是 F01 全部关闭。

### 下一项限定范围

优先继续普通 latent down/up 的实际 CUDA 分派与 `F.linear` 回退契约，避免为了使用已有 batch-invariant 证明而改变基线。只有必要路径涉及时才补固定版本的 PyTorch/外部 helper 证据；不从本机安装版本推断目标 vLLM 的依赖版本。Humming 路径的后续入口是 `vllm/utils/humming.py` 和 `layers/quantization/utils/humming.py` 的实际包装/构造及对应外部版本；未取得固定证据前保持未知，不自动下载整个依赖仓库。Norm provider 若需显式选择或配置新增条件，先提出相容性与接口影响评审。

复现入口（新目录，不覆盖不同内容）：

```bash
.venv/bin/python scripts/audit_kimi3_precision_chain.py \
  --output outputs/m2f01/verified/precision_chain.audit.json \
  --csv outputs/m2f01/verified/precision_chain.audit.csv
```

F01 首批验证：完整 preflight 退出码 0，996 项测试、Ruff/138 文件格式、mypy/98 文件及 695/695 项 M0 核验通过，日志 `outputs/m2f01/preflight.log`。正式 `verified/` 与 `verified_repeat/` 的 JSON/CSV 逐字节一致，全字段回读通过；早期 `final/` 为中间产物，不替代正式报告。C5 产品 JSON/CSV/已验收 HTML 哈希不变。上述为静态审计与工程回归，不关闭 F01，也不证明运行成功。

## C22：原生归约与本地 MXFP8 输出（2026-12-14）

独立入口 `scripts/audit_kimi3_native_boundary.py`，产物 `outputs/m2c22/final/`。新增固定 CUDA sum、torch binding 与 MXFP8 helper 三份源码及复用 LICENSE，收据 `evals/m2/native_boundary_sources.json` 共 4 项；白名单 291。CUDA/binding 没有文件 SPDX，按仓库 Apache-2.0 LICENSE 单独核对，未见文件内相反声明；只对这两个固定路径采用仓库许可依据，仍验证固定 Git blob，不放宽通用采集器。原字节不添加许可证头。

- `_custom_ops.moe_sum` 调用 `_moe_C`，CUDA 注册映射到本文件实现。向量固定/动态 topk 以及标量路径均以 float 累加，再转 scalar_t 写出。有效实例、形状/设备/布局及输入输出 dtype 匹配前提下，可证明 FP32 累加与输入标量类型写出；不证明执行成功。
- 目标要求 contiguous，却按输入 scalar_t 解释指针，未见显式输出 dtype 相等检查。不能把 dtype 不匹配视为安全转换，也不把“不检查”报告为已运行错误。向量路径还依赖 hidden stride、维度、行 stride 及指针对齐；标量路径按输入 stride 读取，不隐含 input contiguous copy。optional topk/expert-map 掩码不自动选入 C21 Contiguous 调用。
- MXFP8 本地 torch 路径以 FP32 做 blocked 量化，value 为 float8_e4m3fn、scale 为 uint8 UE8M0，块大小 32。本地 Triton 明确按同类型分配输出；限定二维非 swizzled，shape 分别 `[M,K]`、`[M,K/32]`，K 为 32 倍数。报告中的 1×64 仅合成契约样例，不是模型维度或资源估算。
- 分派优先外部 FlashInfer；否则符合条件的 ROCm 使用 Triton，其余使用 torch。FlashInfer/XPU 输出仍未知，不能用本地常量或 fake 实现证明外部真实输出。编译 custom op 注册到相同 impl，但不等于编译执行验证。

所有案例未选择；不改变产品指标、历史报告、UI/预览。默认 92 个 MoE 输出未知、AttnRes 条件闭合 95/187 保持。下一步外部 FlashInfer/Humming 及其他量化实现、实际 latent 线性/Norm provider，暂不进行产品回填或关闭 M2。

技术验证：完整 preflight 退出码 0，978 项测试、Ruff/135 文件格式、mypy/96 文件、311 原来源哈希及 695 项 M0 检查通过；新增 4 项收据离线核验通过。针对性 37 项、确定性 JSON/CSV 与全字段回读通过；C21 JSON、C5 产品 JSON/CSV/RI-A12 HTML 哈希保持不变。日志 `outputs/m2c22/preflight-final.log`。无 CUDA 编译、上游执行、Profiling 或人工图审。

## C21：归约、量化入口与 latent 合并边界（2026-12-14）

独立入口 `scripts/audit_kimi3_reduction.py`，产物 `outputs/m2c21/final/`。新增固定 `topk_weight_and_reduce.py` / `utils.py` 两份 Apache-2.0 原始源码与复用 LICENSE，收据 `evals/m2/reduction_sources.json` 共 3 项；白名单 288。runner 复用并核验 C10 收据，旧来源、产品/UI/历史报告不改。

- NoOP 的加权/归约由专家提前完成，但目标对象不同仍执行 shape 检查和 copy；Python 对象相同才跳过复制，不以 storage 相同推断。无目标则返回源。尚不把这些路径计成产品访存字节。
- Delegate 直接调用会报错，须由 prepare/finalize 替换。Contiguous 接受 `[M,topk,K]`（可由二维 view），未在输入应用路由权重时原地乘权重；目标缺失则按源 dtype/device 分配，经 `ops.moe_sum` 写目标。底层累加精度未核验。NaiveBatched 清零或分配目标、按本地专家 gather/加权并 cast 到目标 dtype 后 index_add；不把它选入本地 Standard 配置。
- 量化入口：defer 返回输入别名/无 scale；不 defer 且 quant_dtype=None 返回输入和 scale；未知 mode 保持未知。非 XPU、无 emulation 的 MXFP4 分支明确拒绝；INT8 emulation、非 XPU 的 MXFP8 emulation 也拒绝。其余只证明委托 helper，不宣称输出格式已闭合；NVFP4 emulation 另要求非空 scale。输入量化延期不等于输出 finalize 延期。
- 普通 runner 为 routed 应用输入变换，共享分支保留原输入；已有 shared_experts_input 时跳过重复输入变换。输出裁剪后，非交换输出变换、非 sequence-parallel、TP 或 EP 大于 1 且尚未归约时，先调用 TP all-reduce；再匹配共享归约、缩放、输出变换、out-of-place shared+routed 合并及最终条件归约/零专家处理。TP=EP=1 不触发该早期归约，不等于所有通信为零。

本批收敛辅助边界，不补实际 latent GEMM/Norm 的未知 dtype；92 个默认 MoE 输出未知、AttnRes 条件闭合 95/187、selected=false 保持。下一步底层 moe_sum/量化输出及 Humming 外部依赖，实际 latent 线性/Norm provider；不关闭 M2。

技术验证：完整 preflight 退出码 0，966 项测试、Ruff/130 文件格式、mypy/92 文件、311 原来源哈希和 695 项 M0 检查通过。随后修复新增白名单被通配规则覆盖的问题，并增强所有 288 项的实际 Git 忽略行为断言；修复后针对性 37 项、Ruff/格式及 3 项来源核验通过（未重复全量）。final/repeat JSON/CSV 字节一致；C20 JSON 及 C5 产品 JSON/CSV/RI-A12 HTML 哈希不变。完整预检日志 `outputs/m2c21/preflight-final.log`；无新增运行时执行或人工图审。

## C20：本地 prepare/finalize 与格式兼容（2026-12-14）

独立入口 `scripts/audit_kimi3_prepare_finalize.py`，产物 `outputs/m2c20/final/`；不修改产品配置、不自动选择部署。新增固定 commit 的 all2all 工厂、激活 helper、LoRA mixin、prepare/finalize 包入口与 no_dp_ep 共 5 份 Apache-2.0 原始源码，复用 LICENSE；收据 `evals/m2/prepare_finalize_sources.json` 共 6 项，白名单 286 项。

本批静态结论：

- `make_moe_kernel` 以已选专家类的 monolithic 属性调用工厂并开启新接口。工厂优先处理 passthrough；否则在无 all2all、非 XPU batched 特例、DP=1 条件下返回 NoDPEP，按 monolithic 标志区分两类。本批仅报告条件分支，不把该条件写入 profile；DP>1、all2all、passthrough 的具体实现另行核验。
- 格式关系有方向：同格式兼容，另仅 PaddedStandard 专家可接受 Standard prepare 数据。普通 Marlin、非批式 Humming 与本地 Standard 格式相容；两个 BatchedExperts 类不相容。格式相容不等于可部署，工厂及 post_init_setup 都执行检查。
- LoRAExpertsMixin 不覆盖 batch-invariance；MarlinExperts、BatchedMarlinExperts 通过 MarlinExpertsBase/FusedMoEExpertsModular 继承 FusedMoEExperts 的 false。两类在 batch-invariant 案例中排除。masked/unmasked 激活支持集合均含 SITU；仅说明分派谓词支持，不证明 beta 参数、设备及实际执行。
- NoDPEP 两类均支持 deferred finalize、输出 Standard、单 dispatcher、output_is_reduced=false，topk 索引 dtype 不指定；不外推全模型通信量为零。modular prepare 的 router-weight-on-input 仅支持 topk=1；输入量化延后时返回输入别名和空 scale，否则委托 quantize helper。
- modular finalize 将 Delegate 替换为 Contiguous，再调用 reducer 写入 caller 目标；monolithic finalize 原样返回专家输出，不提供新的 dtype 转换保证。deferred 输出仍不能使用正常 finalized dtype 证明。

默认 92 个 MoE 输出未知、AttnRes 条件闭合 95/187 保持；旧报告不改，所有案例 selected=false，admissible 仅 false/null。下一步核验 reducer/量化 helper、Humming 外部依赖与实际 latent 输入/最终合并；本批不关闭 M2。

技术验证：针对性 47 项通过；完整 preflight 退出码 0，954 项测试、Ruff/125 文件格式、mypy/88 文件、311 原来源哈希与 695 项 M0 检查通过，6 项新增收据离线校验通过。final/repeat JSON/CSV 字节一致、CSV 全字段回读通过；C19 JSON 及 C5 产品 JSON/CSV/RI-A12 HTML 哈希不变。日志 `outputs/m2c20/preflight-final.log`，无新增运行时执行或人工图审。

## C19：Marlin/Humming 条件与 modular 输出生产者（2026-12-14）

独立入口 `scripts/audit_kimi3_remaining_experts.py`，产物 `outputs/m2c19/final/`。继承并重新核验 C18 来源和模型条件，不输入 Artifact，不自动选择后端。

- 固定 Marlin 基类要求 CUDA、能力至少 7.5，MXFP4 权重谓词允许，但量化谓词不检查 activation key；构造器条件不能省略。两侧 FI NVLink 被排除；普通/批式分别为 Standard/BatchedExperts，激活 helper 不同。完整 MRO 的 batch-invariance 和 SITU helper 留待核验，不从基类缺少方法推断最终行为。
- Humming 要求 helper 可用、CUDA、能力至少 7.5；显式允许 batch-invariance，parallel 谓词返回 true，但不证明设备、形状、格式、依赖和其他 oracle 检查通过。MXFP4 的激活键包括未量化、MXFP4/MXFP8 dynamic、FP8 token/128 dynamic。通常延后输入量化，block FP8 例外；这与延后输出 finalize 不同。
- Humming Indexed/Grouped 使用 PaddedStandard + NoOP reducer，Batched 使用 BatchedExperts + Delegate；Marlin 普通/批式也分别为 NoOP/Delegate。NoOP 不等于没有内部归约或没有流量，不据此计算资源。
- 复核 `modular_kernel.py`：`apply` 在 prepare 前用 `hidden_states.new_empty` 分配目标；正常 `_finalize` 将其交给同步/异步 finalize 并返回原目标。因此成功完成、输入 BF16 的条件案例可证明返回缓冲区存储 BF16。`UnfinalizedMoEOutput` 提前返回且须 prepare/finalize opt-in，不沿用该证明；不证明内部累加精度、有效数据或运行成功。

来源：新增两份 Apache-2.0 实现及复用 LICENSE，收据 `evals/m2/remaining_expert_sources.json`；modular 源码复用并核验 C12 收据，逐文件白名单共 281。旧包、报告、产品 schema/profile/CLI/指标、UI 和 previews 不改。默认 92 个 MoE 输出未知，AttnRes 条件闭合仍 95/187。

下一步：具体 prepare/finalize 选择与格式兼容，Marlin MRO/激活 helper，Humming 外部实现准入；实际 latent 输入和完整合并仍须独立核验。本批不是 M2 全量验收。

技术验证：完整 preflight 退出码 0，932 项测试、Ruff/格式/mypy、311 原来源哈希及 695 项 M0 检查通过；3 项新增收据离线核验通过。final/repeat JSON/CSV 字节一致；C18 JSON 与 C5 JSON/CSV/RI-A12 HTML 哈希未变。日志 `outputs/m2c19/preflight-final.log`；没有新增运行时执行或人工图审。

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
| F-C-MXFP4-1 | 显式 v8 和继承该条件的 v9 已核验的选中专家权重，T 为槽数 × K × N，K 按 32 分组。0 MAC、T FLOPs、T 次逻辑解码请求 | [F08 第 3.1 节](M2_F08_INTEGRATION_SPEC.md#31-专家格式精度与费用)。只计组缩放乘法，特殊请求不折算 FLOPs，packed 和 scale 的读取留在 gather |
| F-C-CONTRACT-1 | MAC 为收缩表达式各独立索引维度之积；FLOPs 为两倍 MAC | 普通投影、MLA 四类乘法、动态专家乘法、KDA state matvec；核对所有索引维度及输出，不另乘层数或 top-k |
| F-C-ELEMENT-1 | 加、减、乘、除、标量缩放各 `O` FLOPs，MAC=0 | 广播结果须与输出一致；平方是一次乘法；外积逐项乘，不另计 MAC；常量为 1 也不擅自优化掉逻辑节点 |
| F-C-REDUCE-1 | sum 为 `N-G` FLOPs，mean 为 `N-G` 次加与 `G` 次除 | 轴须显式给出，核对 keepdim/去轴后的 shape；不是按某 kernel 的 padding/reduction 指令计数 |
| F-C-SPECIAL-1 | exp、tanh、sigmoid、rsqrt 各 `O` 次；cast 为 `O` 个逻辑转换请求 | 单列 `special_operations`，不折算为普通 FLOPs；cast 不代表实际发生同样数量的机器转换指令 |
| F-C-COMPARE-1 | reduce_max、greedy argmax 为 `N-G` 次逻辑比较 | 旧计划 Top-K 比较次数仍未知，v8 的 MAC 和 FLOPs 均为 0 |
| F-C-COMPARE-2 | 显式 v8 和 v9 的 92 个 CUDA 融合单组 896 选 16 叶，每个计 3072 + 32 + 80 × 31 = 5584 次顺序比较等价数 | [F08 第 3.3 节](M2_F08_INTEGRATION_SPEC.md#33-top-k)。仅写 special_operations，保留 INT32 输出已计的 64 B，排除相等与控制判断 |
| F-C-MOE-PROJ-1 | 显式 v11 每层共享下投影、路由升维各一份 BF16 [1,7168] 激活，每份 14336 B | [F09-D 第 6 节](M2_F09_CONTRACTIONS_REVIEW.md)。不增加常驻或访问计费。FP32 库请求不赋给计算和累加字段 |
| F-C-MERGE-1 | 显式 v10 每层共享与路由合并输出单份激活有效载荷 1 × 7168 × 2 = 14336 B | [F09-C 第 6 节](M2_F09_MERGE_REVIEW.md)。仅填现有 activation storage，切片与返回视图共用。不改变常驻、访存或峰值 |
| F-C-SLOT-1 | 显式 v9，单有效行的 4 个组各一次整除、取余、槽位乘和加，共 16 次 | [F09-B 第 4 节](M2_F09_ADDRESSING_REVIEW.md)。只计叶级特殊操作，长度加一不重复计入 |
| F-C-PAGE-1 | 显式 v9，24 个 MLA 层各计 6(S+1) 次逻辑寻址操作，MAC 与 FLOPs 各 0 | [F09-B 第 4 节](M2_F09_ADDRESSING_REVIEW.md)。每行整除、取余、页号扩展、两次步长乘和一次偏移加。排除尾部掩码、头组重复及 V 复用 |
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

2026-12-07 人工确认：用户反馈“R1-A12审阅后没有问题”，对应 RI-A12；首批 KDA 接入的技术与人工验收闭合，报告哈希及范围见[人工审阅结论](M2_RUNTIME_INTEGRATION_SPEC.md#ri-a12-人工审阅结论)。上一条的待签核状态已更新；本确认不改变 `partial/not_verified` 或既有未知项，不关闭 M2 整体，不改变旧 M3 C/M4/M5 与 HTTP 范围。

## C6：KDA 卷积边界与物化核验

2026-12-07 用户要求继续完善 M2。本批在已采纳的 M0-03～05 和 R01～R13 下，核验普通单步 Decode 的 `causal_conv1d_update`，先交付独立开发审计，不改 RI-A12 已审阅的 Artifact、HTML、产品 plan/schema/CLI 或资源公式版本。范围仅为显式 KDA 基线、B=1、TP=1、triton/native、有效正状态槽、无 bias/varlen/投机分支；不适用于 Prefill 或其他后端。开发输出使用 `outputs/m2c6/`，不是新的产品结果。

固定证据为已登记 vLLM commit 的 `kda.py`（FP32 卷积参数构造及普通 Decode 调用）和 `causal_conv1d.py`（包装器与 kernel），并复核官方配置、q/k/v 三个卷积权重头部、profile 和输入 Artifact 的固定来源清单。只读源码，不导入执行。错误快照、条件、shape、状态 alias 或相矛盾的权重证据拒绝；权重头部缺失保留未知，不从可编辑的 Artifact 容量反推。

关键区别：调用方先 `empty_like(mixed_qkv_ns)` 分配 `packed_conv_out`；包装器保存 `original_x_dtype` 后才把输入转为 `conv_state.dtype`。因此 kernel 输入为 BF16，而输出仍采用原投影 dtype，不能把输出也填为 BF16。输入转换可能复用原 tensor，也可能另行物化；输出缓冲区明确分配，但其字节数未知。SD 状态的 transpose 是视图，状态原地更新，不分配另一个完整状态池。

令通道数 `C=3HD`，卷积宽度 `2≤W≤7`。遵循 R13 的边界唯一逻辑 payload，不统计 kernel 内的重复 load、padding lane、缓存命中或实际 HBM 事务：

| 边界项 | 元素数 | 宽度依据 | 每层逻辑字节 |
| --- | --- | --- | --- |
| 读：转换后的当前输入 | C | conv state 为 BF16 | `2C` |
| 读：历史状态 | C(W−1) | BF16 活动 slot | `2C(W−1)` |
| 读：卷积权重 | CW | 源码 FP32 参数且三个头部均核验 | `4CW`；证据缺失为未知 |
| 读：状态索引 | 1 | 生产端宽度未核验；注释 int32 / 转 int64 不证明存储 | 未知 |
| 写：原地历史更新 | C(W−1) | BF16 活动 slot | `2C(W−1)` |
| 写：packed 输出 | C | 与原投影相同，格式待核验 | 未知 |

输入转换发生在该 kernel 边界之外，不能把其读写默认为零，也不能在不知道是否物化时再收费。`window/product/sum/sigmoid/silu` 是融合 kernel 内的数学步骤，不据此生成独立读写。索引只按一个有效请求计一份 payload，不把各通道 block 的重复索引加载算进逻辑量。

输出包含每层相关 IR ID、公式、来源 URL/哈希/定位、头部证据、物化条件、已知读写小计与未知原因，以及 JSON/CSV。读/写完整值保持 null；不改变容量、不计算临时峰值或需求带宽。卷积权重读取已存在于产品旧参数计划，**本审计小计不得直接加到现有产品小计**；报告分别列出权重与非权重已知读取。未来产品接入须单独定义区域、唯一计费归属及替换规则，并重新核验报告；注意 `conv_history_write` 位于 convolution 子树之外，不能遗漏或重复收取状态写回。

验收：独立小尺寸与 W 边界公式；错误条件/来源/shape/alias 拒绝；缺失权重及未知精度保守保留；审计不修改输入、不信任输入容量值；JSON/CSV 可重复且对应；真实 69 层核验；完整工程预检。该批完成不关闭 Q03/Q05、M0 或 M2 整体，不沿用 RI-A12 给新产品报告签核。

实施结果：`kda_convolution.py` 与独立入口 `scripts/audit_kimi3_convolution.py` 已完成上述核验，最终输出位于 `outputs/m2c6/final/`。69 层均为 H=96、D=128、W=4；207 个卷积参数头部核验，69 份状态 storage 未重复计数。每层 kernel 边界读取已知小计 884736 B、写入已知小计 221184 B；全部层合计 61046784 / 15261696 B。已知读细分为权重 40697856 B 和输入/历史 20348928 B；没有填写未知项或改变产品数值。

重复运行输出 JSON/CSV 字节一致，CSV 的上下文与 69 行明细可还原全部 JSON。JSON 为 523521 B，SHA-256 `f08cb8c440a02f3f330931c546291450bb2ddea378019b12783c0f949ebce3b1`；CSV 为 515424 B，SHA-256 `3ab99a68d4842e312739bc47145d1256162955559a2c3e3595cffa7860309c43`。C5 已验收 JSON/CSV/HTML 的哈希与 RI 记录一致；未生成新 HTML，不需要把旧人工图审扩大解释为本批图审。

最终 `make preflight M0_REPORT_DIR=outputs/m2c6/preflight_final` 通过：638 项测试（本批新增 39 项）、Ruff/格式、mypy、311 个来源哈希及 695 项 M0 检查通过。单独检查新审计入口的 mypy 也通过。验证摘要在 `outputs/m2c6/validation.json`；不表示运行时执行、完整模型资源或真实硬件时延已验证。

## C7：投影与状态索引生产端证据

2026-12-07 用户授权继续补齐生产端证据。本批沿 C6 核验范围追踪 KDA 普通 Decode 的 packed 投影与状态索引，必要时补采**同一 vLLM commit** 的公开实现。补充来源采用单独清单与逐文件校验，不改 M0 原始收据、既有产品来源清单、C5/C6 产物、profile 或 schema。下载仅限已核验 Git tree 中的显式源码白名单和许可证，核对大小、Git blob SHA-1、SHA-256，保留 SPDX；不执行源码、不获取权重。

投影证据需串起官方量化 ignore、KDA 的融合投影构造/拆分、实际线性实现与条件优化路径；checkpoint BF16 或通用 model_dtype 单独不能证明激活输出。索引需串起 block table 分配、模型元数据传递、普通切片及 CUDA Graph staging；两条路径须分别核验，不借用 speculative index 或 int64 slot mapping 的格式。若证据仅覆盖某分支，输出条件化结论与剩余缺口，不能提前回填全局 dtype。

最终交付为补充来源清单、逐项生产链结论、独立验证与复现入口；资料不完整时明确技术阻碍。任何有据可依的新字节数仅作为开发核验，不自动合并进 C5 指标或 C6 原报告。卷积/递推产品接入及图形更新不属于本批。

### C7 本批结论与适用边界

实现 `scripts/audit_kimi3_producers.py`，先复用 C6 的 profile、快照、权重头部与 IR 核验，再验证补充来源。[来源收据](../evals/m2/kda_producer_sources.json)含 18 份新增源码和原有 Apache-2.0 LICENSE；全部与 M0 固定 Git tree 的 blob/大小匹配。新增源码共 549399 B，保留原字节、版权和 SPDX，逐文件放行；M0 收据、`sources.zip` 及产品来源清单不变。未导入、安装或执行 vLLM。

| 核验对象 | 生产端证据与结论 | 限制 |
| --- | --- | --- |
| 普通 Decode 索引 | `gpu/block_table.py` 的 `StagedWriteTensor(dtype=torch.int32)` → 同 dtype 分配 → `zeros_like`/gather → GPU runner → hybrid `prepare_attn` → `CommonAttentionMetadata.block_table_tensor` → Kimi builder 的 `[:,0]` → `decode_conv_indices` | 限已核验 **V1 GPU runner、PCP=1、非 align、非投机普通 Decode**；不扩为其他 runner/平台或恢复分支 |
| CUDA Graph / 元数据复用 | Kimi builder 继承 GDN；GDN 的 `non_spec_state_indices_tensor` 明确分配 INT32，Kimi FULL graph 复制/切片与继承的 `update_block_table` 路径均保留宽度 | 分别核验两个条件分支，不替用户选择 CUDA Graph 模式；INT64 slot mapping 不是该索引 |
| 投影量化 | 官方 **`text_config.quantization_config`** 的 `re:.*self_attn.*` ignore → 空 quant scheme → 未量化线性方法，无 transform 配置 | 限固定 checkpoint 配置、无额外在线量化/transform 覆盖；不能用全局 MXFP4 判断 KDA，也不能由未量化推断输出 BF16 |
| 投影布局 | 普通 `in_proj_qkvgfab` 的 `[HD,HD,HD,HD,D,H]` 经 split 得 QKV/g/f_a/beta，f_a 再过 f_b；TP=1、H=96、D=128 时共 49376 元素，16 对齐 padding=0，QKV 为 36864 元素 | 元素数量不是字节数；split/view 不代表每片独立分配，未新增容量计费 |
| 条件优化 | overlap 启用门槛 TP=8，本基线 TP=1 不选；GEMM 后端分派、skinny 沿用输入 dtype、FlashInfer BF16 包装器显式指定 BF16、低时延 BF16 准入均有定位 | 尚未闭合所有层输入 dtype、实际后端和运行覆盖，不声称全路径逐位等价 |
| 转换/物化 | C6 输出先 `empty_like` 原投影，输入随后转状态 BF16；若原投影已 BF16，不发生 dtype 转换，否则需转换 | 条件仍未选择；输出 dtype/字节、转换物化及边界外流量未知。AttnRes 沿用 prefix dtype，需继续追溯跨层生产链 |

JSON/CSV 为源码结论附 URL、不可变 commit、哈希、行号。哈希仅证明来源身份，不是自动证明所有运行分支；静态推导与公式测试不替代 Profiling。产品 profile 未新增 runner/linear-backend 字段，**index 条件结论未写入产品 IR**。

上述条件下，每层卷积 kernel 唯一边界索引 payload 为 `1 × 4 = 4 B`，69 层合计 276 B。读完整边界值为每层 884740 B、合计 61047060 B；写入仍仅有已知小计 15261696 B，完整写入为 null。“完整读取”仅指已列出的 kernel 边界，**不是卷积模块总流量、全图流量或 HBM 流量**。不含重复索引加载、metadata 构造、host/device staging 或 padding 请求。递推区域若读取同一索引，应在自己的边界计费，本批不改其值；不将 C7、C6、C5 小计相加。

最终 JSON/CSV 在 `outputs/m2c7/final/`，`repeat/` 重跑逐字节一致；CSV 的上下文与 69 行边界可完整还原 JSON。JSON 为 598619 B，SHA-256 `6cfe9117acfee7d03253786370cdbb7ae0d9d0fcf14c62e374a940f65388dd02`；CSV 为 578940 B，SHA-256 `de7f32946fabc30f5fef5d50dca9e95cf9928ea10bee1be74439d52806a91694`。C5 已验收 JSON/HTML、C6 JSON/CSV 哈希不变；未生成新图或扩大 RI-A12 签核。

验证：`make preflight M0_REPORT_DIR=outputs/m2c7/preflight_final` 通过，660 项测试（新增 22 项）、Ruff/62 文件格式、mypy/38 文件、311 个原来源哈希及 695 项 M0 检查通过；补充来源 19 项单独校验通过。新增测试涵盖清单/原文/树/符号链接篡改、缺失恢复、重复不覆盖、独立投影元素枚举、未知保留和 CSV 回读。未新增依赖、改 CI、schema、产品 CLI 或执行浏览器/人工图审。

下一步：补齐模型输入/AttnRes/跨层输出到 KDA hidden_states 的精度传递，以及在线量化覆盖与线性实现选择条件；若需增加运行基线选项，先评审，不自行固定。再定义卷积区域唯一归属、旧参数读取替换、`conv_history_write` 与边界外 cast 的处理，进入独立产品接入。M0/M2、Q01～Q05、完整池和临时峰值未关闭。

## C8：跨层激活精度与线性后端条件

2026-12-07 用户授权继续补齐跨层激活精度与线性后端条件。本批沿 C7 独立审计推进，不更改产品 schema、profile、指标或旧报告。核验 token embedding/模型加载 dtype、AttnRes 的原地 prefix 与 block 写入、每个 block 首层的 prefix 替换，以及 KDA 投影/输出线性分派。必须区分存储 dtype、内部累加 dtype、后端准入条件和用户尚未选择的运行配置；不把某一 GPU 或环境开关默认为已选。

新增源码仅限同一固定 commit 的显式小型白名单，保存独立收据、原版权和许可证，核对原 Git tree/文件哈希，不执行上游代码。结果为独立逐层 JSON/CSV 与条件表；不能证明的支路阻断相关推导而非默认 BF16。若因新配置选择才可继续，先登记并请求评审。验证包括跨层 prefix 替换传播、未知阻断、后端条件、来源篡改、重复导出及原 C5～C7 不变。

### C8 条件化精度结论

实现 `activation_analysis.py` / `scripts/audit_kimi3_activations.py`。读取 C5 Artifact 后复用 C6 的固定 profile、来源、权重头部及 KDA IR 校验，并核对全部层组的 ID、层号和父阶段。另验证 C7 与 [C8 补充来源收据](../evals/m2/activation_sources.json)，不把新增资料混入旧产品快照。报告为 `conditional_proof_not_new_profile_selection`，**不是新增默认运行配置**。

本批证明的条件：NVIDIA 普通 Decode、原 loader/model BF16、既定 TP=PP=1/SP 关闭、token ID 经原 embedding、无外部 inputs_embeds/模型补丁/adapter、无覆盖 KDA 线性层的在线量化/激活/transform 配置、无外部 autocast，并遵循所列普通算子契约。不是声称已观测服务器按这些条件运行。

| 环节 | 固定源码结论 | 推导边界 |
| --- | --- | --- |
| 模型加载与 Embedding | 原 loader 在 `set_default_torch_dtype(model_config.dtype)` 中创建模型；文本 embedding 未指定额外量化/dtype，权重按默认类型分配；TP=1 直接 `F.embedding` | 在上述 BF16/token-ID 条件下得到 BF16 起点；外部 embedding 旁路不能直接沿用 |
| prefix 与 block storage | 初始 `prefix_sum=hidden_states`，block_residual 用 `new_empty`；Triton prefix 加法内部 FP32，再写回原存储 | 内部 FP32 不等于 prefix 存储 FP32，也不证明全部中间算子精度 |
| Attention 前/后 AttnRes | Triton 输出 `prefix.new_empty`；原生包装器输出 `empty_like(prefix)` | 两个输出分配分支都保留 prefix 类型，不必为了存储类型选择某张 GPU |
| 跨层替换点 | 零基层号 **0、12、24、36、48、60、72、84** 在 post-attention 将 prefix 替换成当前 Attention 输出；官方配置中这 8 层全部为 KDA | 不是“所有层相同”；若替换点换成尚未证明输出类型的层，后续 prefix 推导必须变未知 |
| KDA 输出链 | 投影分片保留线性输出类型；`core_attn_out` 按输入 hidden_states 类型预分配，再经 o_proj；TP=1 排除 GEMM-RS/AR，TP=8 projection overlap 也不适用 | 在已列明未量化 BF16 线性分支下，prefix 替换仍为 BF16，因此可归纳到后续层 |

真实 93 层的条件化传播核验得到：全部 prefix、block storage 和 AttnRes 输出至 Attention/MLP 的边界为 BF16；其中 **69 个 KDA 层的输入、已覆盖投影边界、core 输出与 o_proj 输出为 BF16**。这里不包括 AttnRes 的全部输入参数：24 个 MLA 的输出、MLP/MoE 输出和内部激活/累加仍保持 null，不能扩大为“全模型所有激活都是 BF16”。未证明的线性覆盖或 prefix 替换源会阻断传播；测试覆盖这种失效情况。

在该条件证明中，卷积原输入已 BF16，`to(conv_state.dtype)` 不产生 dtype 转换副本，`empty_like` packed 输出也是 BF16；这是条件化物化结论，**未写入产品字段、未新增访问/容量/峰值数值**。C5/C6/C7 小计均保持原样，不相加。

### C8 线性后端条件表

| 分支 | 主要准入与回退 | BF16 存储结论 |
| --- | --- | --- |
| CUDA auto | 未量化方法按配置分派；skinny 需计划/shape/token 数、CUDA 二维输入、BF16、权重连续性及行 stride 满足；否则 F.linear | skinny 按输入 dtype 分配；普通 BF16 输入/权重 F.linear 保持 BF16，限无外部 autocast 的算子契约 |
| FlashInfer CuTe DSL | 显式选择且环境支持；CUDA SM100 family、同设备 BF16、连续/非空、K 为 128 倍数、32 字节地址对齐等；不满足回退 F.linear | 包装器显式 `out_dtype=bfloat16`，不是 FP32 累加类型推断 |
| Batch invariant | CUDA 下 `VLLM_BATCH_INVARIANT` 优先于普通 GEMM 分派 | 检查输入/权重同类型，未指定 out_dtype 的 persistent matmul 按输入类型分配 |
| KIMI low-latency | BF16 model、设备/shape 表命中、原方法恰为未量化；运行时还检查输入/权重布局；不满足或计划无输出回退父方法 | CuTe 或 DSV3 输出保留 BF16；不声称特定设备或 shape 一定命中 |
| 在线量化/激活覆盖 | `resolve_quant_method` 在 checkpoint 方法之后处理 online target；未量化层也可被替换，部分 target 可改激活配置 | 超出上述证明；不能仅凭官方 self_attn ignore 推断最终线性实现 |

`auto` 是选择策略，不是 kernel 名；本审计的所有后端条目 `selected=false`。不自动选择 GPU、linear_backend、batch-invariant 或在线量化配置，不声称数值逐位等价、运行成功或性能已验证。

### C8 保留的核验缺口

- 原生 AttnRes 的 C++ kernel 将相关参数按 BF16 指针解释，**没有因此自动把未知 delta 转换为 BF16**。本批确认输出分配类型，但 MLA/MoE delta 与全部权重参数是否满足原生调用契约仍须分别核验；存储类型证明不是 kernel 参数/计算正确性验收。
- 产品 profile 尚未表达在线量化/外部 autocast 等覆盖条件。若下一步要将本条件证明选入产品，需先明确这些边界及后端适用范围，不因生成了审计结果就默认为已选。
- 下一步优先核验原生 AttnRes 的 delta/权重参数条件，随后形成卷积区域产品接入规格：唯一计费、替换旧权重计划、覆盖 sibling `conv_history_write`、显式处理输入 cast。暂不新增型号建议、时延预测、Profiling 或图形报告；M2、Q01～Q05 仍未关闭。

### C8 本批验证与交付

2026-12-08 收尾：最终 JSON/CSV 在 `outputs/m2c8/final/`，重复运行在 `outputs/m2c8/repeat/`，两次逐字节一致；CSV 上下文与 93 条层记录可还原完整 JSON。JSON 为 164160 B，SHA-256 `2c5a83b71627dcc138aa35f8c6dabe1d6302d2ceb84fa3444e7d933a146744a6`；CSV 为 168372 B，SHA-256 `17930b59f79bdd2bafa6c95b8e7a9b879f3dc3d0458bb6ce30c0e41dd889978e`。

完整预检 `make preflight M0_REPORT_DIR=outputs/m2c8/preflight_final` 通过：686 项测试、Ruff/67 文件格式、mypy/42 文件、311 个原来源哈希及 695 项 M0 核验。新增 26 项测试覆盖跨层替换与未知传播、层组绑定、来源/tree/收据篡改、缺失恢复与拒绝覆盖、输入不变、重复导出和 CSV 回读。C8 的 11 项补充来源另行离线验证通过（10 份新增源码及原 LICENSE）；没有修改原 M0/C7 收据和 zip。

C5 JSON/CSV/已验收 HTML、C6 与 C7 JSON/CSV 的哈希保持原记录不变。本批不含新图表，未运行浏览器或新增人工图审，不扩大 RI-A12 签核。上述验证是本地静态分析与工程回归，不是 GPU 执行、Profiling 或完整模型语义验收。

## C9：原生 AttnRes 参数契约核验

2026-12-08 用户授权执行 C8 的下一步。本批独立核验普通 Decode 的 Attention 前/后及最终 AttnRes 调用，逐项记录 prefix、delta、blocks、score norm/projection 与可选 output norm 的 shape/存储类型、生产端、权重头部和原生准入条件。复用 C8 明示条件，但不把它选入产品 profile；输出分配类型和参数有效性分开，未知的 MLA/MoE 输出不能因被传给原生 kernel 就补成 BF16。

新增来源限同一固定 commit 的 RMSNorm、默认权重加载及其 `copy_weight_` 实现，独立收据/哈希/许可核验，不改旧来源包。交付独立 JSON/CSV、条件/缺口与卷积产品接入的待评审边界；不修改产品字段或旧报告。验证包括调用枚举、block 写入/最终调用、delta 来源及未知保留、权重 shape/头部缺失或冲突、来源完整性、只读性与确定性。本批不承担 GPU 执行正确性、性能或完整模型验收。

### C9 参数与调用结论

实现 `attnres_analysis.py` / `scripts/audit_kimi3_attnres.py`，复用 C8 的场景/来源/IR 校验，另核对全部 AttnRes 调用节点及权重头部。限定 **stock model.forward、PP=1、无辅助隐藏状态采集/专用 Decode 路径**；C8 的普通 BF16、无额外覆盖条件扩展到 MLA 的 gate/o_proj 与 AttnRes 参数，不改变 profile。最终 AttnRes 的可选 output norm 是 `None`，之后的模型 final norm 不算进本次调用参数。

| 参数/生产链 | 静态证据与本批结论 |
| --- | --- |
| score norm 与 output norm | RMSNorm 默认按 torch dtype 分配；模型未传独立 dtype；默认 loader → `copy_weight_` → `dst.copy_(src)`。BF16 loader 下目标参数保持 BF16，不是用文件 dtype 替换目标存储 |
| score projection | `ReplicatedLinear(H,1,quant_config=None)` 按默认参数类型分配，shape 检查后复制，调用前 squeeze；参数 `[1,H]`、传入 `[H]`，条件化 BF16。没有在线量化 resolver，不按专家权重处理 |
| KDA Attention delta | C8 投影/core/o_proj 边界证明；非 block 替换层的 post-attention delta 为条件化 BF16 |
| MLA Attention delta | Q-LoRA 路径按 hidden_states dtype 分配 attn_out，门控为 `attn_out * sigmoid(gate)`，最后 o_proj；在无 MLA 线性覆盖/外部 autocast、既定未量化线性条件下，24 层 MLA **最终输出边界**为 BF16。不证明内部格式/累加或实际 kernel 成功 |
| MLP/MoE delta | pre-attention 接前一层 MLP 输出，最终 AttnRes 接最后一层 MLP；dense down_proj 与不同 expert runner 的输出链尚未闭合，保留 null。不能因被原生 BF16 指针消费而默认 BF16 |
| 原生准入 | H=7168、dense prefix/delta/output 行、block 数 0～8、有效写入索引、SM100 family、已编译 op。shape 条件不等于 dtype、同设备/布局条件已满足；不选 GPU/native，不证明运行正确 |

真实固定模型共 **187 次调用（93×2+1）**、**560 个权重参数**；560 个头部均为 BF16、shape 与构造一致。首次 pre-attention 和 8 个 block 首层的 post-attention 共 9 次无 delta。85 个 post-attention delta 中，61 个来自 KDA、24 个来自 MLA。在本批条件内，94 次调用的参数存储类型闭合（首次 pre-attention + 全部 93 次 post-attention）；剩余 93 次仅 delta 类型未闭合（92 次 pre-attention + 最终调用），对应 1 个 dense MLP 和 92 个 MoE 输出。**94 不是 GPU 验证成功数，93 不是运行失败数。**

逐调用保存参数 shape/dtype、delta 生产端、权重来源/哈希、block 索引、dtype 状态及静态 shape 准入结果；`native_selected=false`、`runtime_execution_verified=false`。缺失头部保留未知，shape/非浮点格式冲突拒绝。首层 score 参数虽不参与历史块打分，仍按实际传参核验，不据参数表计算访问量。

### C9 交付记录

最终报告位于 `outputs/m2c9/final/`，重复生成位于 `outputs/m2c9/repeat/`，JSON/CSV 均逐字节一致，CSV 可还原全部上下文及 187 条调用记录。JSON 795919 B，SHA-256 `82fba20e4c88b882c874b1e29b05a37e04abf7f04470acc9cff6a77178d4879d`；CSV 766801 B，SHA-256 `a91d4f96122d80155080f73b147359c46277c8f9a71910a04283e1712ba347bc`。

补充来源收据 `evals/m2/attnres_sources.json` 共 4 项：3 份新源码及原 LICENSE，新增 107651 B。逐文件核验固定 Git tree/blob/SHA-256/大小和 Apache-2.0 SPDX，原始字节不改，来源白名单当前为 244 项。默认离线校验，显式 `--fetch` 只恢复缺失项，旧 M0/C7/C8 收据和 zip 不变。

完整预检 `make preflight M0_REPORT_DIR=outputs/m2c9/preflight_final` 已通过：719 项测试（本批新增 33 项）、Ruff/72 文件格式、mypy/46 文件、311 个原来源哈希及 695 项 M0 核验；完整输出在 `outputs/m2c9/preflight-resume.log`。4 项补充来源另经离线校验。C5～C8 的 JSON/CSV 及已验收 C5 HTML 哈希不变；无新增浏览器、人工图审或 GPU 执行验收。

### 卷积区域产品接入的待评审边界

以下是接入准备，不是已冻结接口或实现批准；不新增 profile 字段，也不将 C9 结果回填产品。

1. **条件入口**：明确固定源码、普通非 align/非投机 runner、BF16 激活/线性无覆盖条件在产品计划中的表达；缺条件不得自动选定或回填 BF16/INT32。MLP/MoE delta 缺口仍需展示，不据分配类型证明宣称完整路径有效。
2. **区域归属**：卷积成员包含 convolution 子树及 sibling `conv_history_write`，数学计数不变；只替换同区域旧权重读取，不叠加 C5/C6/C7 总数，递推区域自己的索引边界单独计费。
3. **转换与输出**：输入 cast 在 kernel 边界外；只有原投影 BF16 已证实且条件明确选入时，才标记无 dtype 转换副本。packed 输出按原投影 dtype，而非按 conv state 盲填；其他情况保留未知。
4. **验收**：独立公式与重叠/遗漏/别名/替换负例、旧默认兼容、真实图父级去重、JSON/CSV/HTML 对照及新报告人工审阅；不自动更新 previews 或沿用 RI-A12。全池、峰值、HBM 流量与 M2 全量仍有缺口。

下一项技术工作聚焦 dense MLP/MoE 的**最终输出边界**及条件分支，不必先实现全部内部资源核算。需要扩展 profile/接口时再评审，不把已采纳运行基线重新交给用户选值，也不让用户猜选 delta dtype。

## C10：dense MLP / MoE 最终输出边界

2026-12-08 用户授权继续下一步。本批沿 C9 的 93 个未知 delta 生产端核验 dense MLP、共享专家及普通 latent MoE runner 的最终返回类型。限定已有 TP=1、EP/SP 关闭及 stock forward 条件；不自动选择专家/GEMM 后端，不以消费端 BF16 指针反推生产类型。量化 ignore、SiTU 输出分配、共享输出与 routed 输出合并分别提供固定来源证据。未覆盖的后端/覆盖分支显式保持未知；边界存储证明不扩为内部算术、设备有效性或执行成功证明。

交付独立 `outputs/m2c10/` JSON/CSV、逐层输出/消费调用绑定、条件与未知项，以及来源完整性、分支/未知传播、只读性和重复导出测试。新增公开来源按固定 Git tree/blob、许可证和哈希独立登记；不改 C5～C9、产品 profile/schema/CLI/指标或 previews。卷积产品接入仍须单独评审条件入口与唯一计费。

### C10 条件化结论与新缺口

入口 `scripts/audit_kimi3_mlp.py`，实现 `mlp_analysis.py`。复用 C9 的来源/profile/调用核验，逐层绑定 `.ffn` 和下一层 pre-attention（末层绑定 final AttnRes），不修改 C9 的历史报告。

| 边界 | 本批证据与结论 |
| --- | --- |
| 第 0 层 dense MLP | 官方 ignore 同时覆盖 gate/up/融合 gate_up/down；279 个 dense/共享权重头部中的 3 个属于该层。普通 BF16 loader、已覆盖未量化线性实现、无额外覆盖条件下，gate-up → SiTU → down 输出 BF16 |
| 92 层共享专家 | `block_sparse_moe.shared_experts` 明确被 ignore；276 个权重头部均 BF16，shape 符合两共享专家的合并中间维。共享专家按原始 hidden input 计算，串行/异步包装保留返回类型，条件化输出 BF16 |
| SiTU | native 内部 FP32 运算后 `.to(x.dtype)`；CUDA 按 `x.dtype` 分配输出。说明边界存储类型，不把内部累加也写成 BF16 |
| MoE 最终汇合 | TP=1 排除 LatentMoERunner 的 TP>1 融合尾部；EP 关闭排除 MegaMoE。普通 runner 调用 routed transform 时**不传 residual**，随后执行 `shared_output + fused_output`，不能借共享输出类型证明整体输出，也不能误用另一分支的 `residual.addmm_` |
| latent 上/下投影 | 92×2=184 个实际前缀 `block_sparse_moe.routed_expert_{down,up}_proj` 不匹配现有 ignore；按所读未修改的 `Linear` 配置会分派到 MXFP4 scheme。实际头部都是普通 BF16 `.weight`，未找到对应 `.weight_packed` / `.weight_scale`；此为**配置分派与权重头部的衔接缺口**，不是实测加载/执行失败 |

真实 93 层报告中，1 个完整 dense 输出可条件化闭合，92 个共享输出可条件化闭合，但 92 个完整 MoE 输出仍未知。AttnRes 的条件化参数 dtype 闭合从 C9 的 **94/187 增至 95/187**；其余 **92 次**仍缺 MoE delta。279 个 dense/共享参数头部与另 184 个 routed 投影头部均核验，checkpoint dtype 和运行时类型仍分开记录。没有选 GPU、专家 kernel 或 MXFP4 线性后端，不证明 native 调用能成功执行。

下一步先核验**配置规范化、量化方法选择及加载链**是否补全上述衔接，再沿实际适用的专家/latent 输出边界收口。不能通过直接给原配置补 ignore、把 BF16 checkpoint 当运行时类型，或把未核验路径假设为可执行来跳过此项。若最终需要新增配置条件或修改产品契约，单独提交评审；本批不做修复假设。

### C10 交付记录

新增 6 份同 commit Apache-2.0 实现，共 89810 B，独立 `evals/m2/mlp_sources.json` 登记 7 项（含原 LICENSE），来源白名单当前 250 项。`scripts/mlp_sources.py` 默认离线校验，显式 `--fetch` 仅恢复缺失项；旧 M0/C7～C9 收据和 zip 未改。

最终结果位于 `outputs/m2c10/final/`：JSON 581482 B，SHA-256 `76e098464ed9ce5b26ad72f2a59007051409ff18c7ec08b4e7c84b4e1b64d9ad`；CSV 567612 B，SHA-256 `2cc8844efe23c6dfe942f040dce415941d5ab5c60353411e41e6446784831518`。`outputs/m2c10/repeat/` 两次导出逐字节一致，CSV 可完整还原报告。

完整 `make preflight M0_REPORT_DIR=outputs/m2c10/preflight_final` 退出码 0：747 项测试（新增 28 项，224.84 s）、Ruff/77 文件格式、mypy/50 文件、311 个原来源哈希及 695 项 M0 核验通过；完整日志在 `outputs/m2c10/preflight-final.log`。7 项补充来源另经离线验证，C5～C9 的 11 个历史产物哈希不变。审计工程交付完成，**92 个 MoE 输出类型及 M2 全量仍未闭合**；无新浏览器/人工图审或 GPU 验证。

## C11：配置规范化与 latent 投影加载链

2026-12-09 沿 C10 继续核验模型初始化之前的配置处理、方法选择、参数构造与加载分发。只交付独立审计，不改变产品 profile/schema/CLI/指标、UI、历史报告或 previews。

固定实现的 `KimiK3ForConditionalGenerationConfig` 在量化方法解析前，同时处理 HF、text 和 model-architecture 三份配置：当 `quant_method=compressed-tensors` 且顶层 `format=mxfp4-pack-quantized` 时改为 `mxfp4`。随后 `Mxfp4Config` 对普通 `LinearBase` 返回未量化方法，而不是 C10 直接按原始配置分析的 compressed-tensors MXFP4 Linear scheme。本批须逐一核对 184 个 latent 投影的普通 weight 名称/shape/头部与此条件路径，区分普通首次加载、额外在线量化/插件覆盖及显式量化参数冲突；不执行下载代码。

C10 的 `configuration_header_gap` 是历史中间结论，不能用来断言实际默认路径加载失败。C11 即使补齐这条衔接，也不自动证明 routed 专家输出精度、整个 MoE 返回类型或 GPU 执行成功；所有产品未知值保留。新增固定来源独立登记许可、Git blob 与 SHA-256，测试条件分支、未知传播、来源完整性、只读性和 JSON/CSV 重复导出。

### C11 条件化核验结果

入口 `scripts/audit_kimi3_loading.py`，实现 `loading_analysis.py`。重新核验 C10 前置证据和头部，不读取历史报告充当权威输入，不运行上游源码。

| 环节 | 已核验的条件与边界 |
| --- | --- |
| 配置入口 | 官方 `KimiK3ForConditionalGeneration` 注册到专用更新器；`ModelConfig` 先运行更新器，再解析量化。K3 HF 配置把 text 量化配置传到 root；更新器同步处理 root/text/architecture，而非仅改其中一份 |
| 规范化条件 | 同时匹配原始方法 `compressed-tensors` 和**顶层**格式 `mxfp4-pack-quantized`。只有 group 格式匹配不够；不把所有模型或其他 checkpoint 格式都改为 mxfp4 |
| 量化选择 | 在无自定义方法覆盖、额外在线量化等条件下，默认方法为 `mxfp4`。显式指定相同方法兼容；仍显式指定 `compressed-tensors` 会与规范化后的方法冲突。GPT-OSS 专用覆盖要求其 model_type，不能用于 KIMI |
| 普通线性层 | `Mxfp4Config` 的 `LinearBase` 分支返回 `UnquantizedLinearMethod`；不继续套用原 compressed-tensors 的 Linear group。`SupportsQuant` 的名称/融合映射不是把 BF16 weight 自动量化为 MXFP4 |
| 184 个 latent 投影 | 92 层的 down/up 都是 ReplicatedLinear；参数名为普通 `.weight`，shape 与经 C10 校验的 BF16 头部相符。普通 BF16 首次 loader 下，构造目标参数为 BF16，复制按 shape 检查；不存在 C10 假定的 packed/scale 必需项 |
| 名称分发 | `AutoWeightsLoader` 递归分发到模型 loader。专家 `.weight_packed` 的重命名与 gate/up 合并不作用于这些 latent 普通 weight；不能用专家重命名解释成 latent 在线量化 |
| 未知边界 | 只证明上述条件下名称、shape、参数 dtype 衔接；不证明完整模型加载、硬件适用性、专家输出 dtype、所有 GEMM 后端或执行成功。92 个 MoE 输出仍未知，AttnRes 条件化 dtype 闭合仍为 95/187 |

**C10 的 184 个分派/头部缺口在上述规范化路径下已解释**，无需更改官方 ignore，也没有证据表明这 184 个投影因此加载失败。C10 原 JSON/CSV 保留为历史推导；本节是其后续澄清，不能继续把直接使用原始 compressed-tensors 配置当作已证实的默认执行路径。

新增 5 份同 commit Apache-2.0 实现，共 348457 B；`evals/m2/loading_sources.json` 登记 6 项（复用原 LICENSE），白名单共 255 项，旧包/收据不变。来源入口 `scripts/loading_sources.py` 默认离线验证，缺失时显式 `--fetch` 只恢复固定 blob。

下一步沿 `Mxfp4MoEMethod` 的实际专家接口核验 routed 输出及 latent up 输入/返回、最终 shared+routed 合并；未指定后端时按条件分支保留未知，不用 checkpoint dtype 或消费者指针替代生产端证据。卷积产品接入仍须单独评审，不关闭 M2。

### C11 交付与验证

最终目录 `outputs/m2c11/final/`：JSON 350973 B，SHA-256 `0aa640a3755147b43b0af7e1a171fe69a5eec9b74672d93ea5c7802319f5a54a`；CSV 349901 B，SHA-256 `2ed93ee25f3854633253a759f5094ce7ad5b27166961f7354109f38d04a882d6`。`outputs/m2c11/repeat/` 两次导出逐字节一致，CSV 可还原全部 JSON 字段。

`make preflight M0_REPORT_DIR=outputs/m2c11/preflight_final` 退出码 0：**783 项测试通过**（新增 27 项；208.67 s），Ruff/82 文件格式、mypy/54 文件、原 311 项来源哈希与 695 项 M0 核验通过；日志 `outputs/m2c11/preflight-final.log`。6 项 C11 补充来源另经离线验证；C5～C10 共 13 个历史产物哈希不变，包括原 analysis JSON `01e43606…`、节点 CSV `f7ae5583…` 和 RI-A12 HTML。UI/presentation、产品契约/profile/CLI、旧来源包与 previews 未变；不新增浏览器、人工图审、GPU 或 Profiling 验证，不宣布 M2 全量完成。

## C12：专家输出接口与 latent 尾部条件审计

2026-12-10 用户授权继续下一步。沿 C11 的规范化 mxfp4 接口追踪专家返回值、latent RMSNorm/up 投影与 shared+routed 合并；首批区分 modular-finalized、monolithic 和 deferred-finalize，不预选 GPU 或专家后端。模块化出口的缓冲区 dtype 证明不是所有后端精度证明，更不是 kernel 执行/数值正确性验证。固定来源、新增 norm 参数头部和条件/未知传播测试分别登记，产物使用 `outputs/m2c12/`，不改旧审计、产品指标、UI 或 previews。

### C12 首批范围与结论

独立入口 `scripts/audit_kimi3_experts.py`，实现 `expert_analysis.py`。复用 C11 的来源/配置/latent 权重核验，额外绑定每个 MoE 的 `routed_expert_norm.weight` 头部。输出为接口条件审计，不选择实际专家后端：

- **modular-finalized**：`FusedMoEKernelModularImpl.apply` 用原始 hidden_states 的 `new_empty` 分配最终输出；同步/异步 finalize 写入并返回该缓冲区。因此“输入 BF16 且使用此完整归并路径”可推出最终专家输出缓冲区 BF16；这是显式前提，不是本 profile 已选路径。内部量化和累加精度仍未知。
- **monolithic**：返回专家实现及其 prepare/finalize 的结果，没有上述统一输出缓冲区保证，不能套用 modular 结论。
- **deferred-finalize**：返回包含逐路由 GEMM2 输出/路由权重/映射的结构，绕过普通最终输出。不是完整 token 输出，也不能仅凭结构类型确认 dtype。TP=1 的普通 latent 尾部不能借 TP>1 融合消费者证明该路径适用。
- **latent 尾部**：固定配置启用 RMSNorm；其参数构造与 checkpoint 头部可核验，但 forward 委托给 `ir.ops.rms_norm`。下一批须核验该 IR 算子的实现选择及返回精度，再串联 down/up GEMM 的实际边界。普通 runner 不传 residual，最终是 shared+routed 相加，不能利用另一分支的 `addmm_` 或共享 BF16 推断整个结果。

首批仅交付接口分支、norm 元数据和剩余证明义务；**不宣称整个专家/latent 尾部已闭合**。92 个 MoE 输出继续未知，AttnRes 条件化 dtype 闭合仍为 95/187；不回填产品 dtype/容量/流量。来源新增 3 份固定 Apache-2.0 实现（164252 B），`evals/m2/expert_sources.json` 含 4 项（复用 LICENSE），白名单 258 项；旧包/收据不变。

### C12 首批交付与验证

正式产物 `outputs/m2c12/verified/`：JSON 571566 B，SHA-256 `b7cc21297aff00a42f19797555bc97c7d4b2471a375f880c9130de29d1e2324a`；CSV 561724 B，SHA-256 `71970e31e981864001a1e3a6981cc92e4932933cc2870b7c2ece145baab14e9f`。`repeat/` 逐字节相同，CSV 全字段回读一致；早期 `final/` 留作中间调试产物，不覆盖。真实 92 个 norm 头部均为 BF16 `[3584]`，不等于 norm 激活类型证明。

完整 `make preflight M0_REPORT_DIR=outputs/m2c12/preflight_final` 退出码 0：800 项测试通过（新增 17 项，234.84 s），Ruff/87 文件格式、mypy/58 文件、311 个原来源哈希与 695 项 M0 核验通过；日志 `outputs/m2c12/preflight-final.log`。4 项新增收据来源另经离线验证；C5 产品 JSON/CSV 及 C11 JSON/CSV 哈希未变，UI/presentation、产品契约/CLI/profile、旧来源包和 previews 无改动。无新 GPU、浏览器、人工图审或 Profiling 验证，M2 全量仍未闭合。

## C13：latent 尾部的 IR 分派与条件精度链

2026-12-10 沿 C12 继续独立审计，入口 `scripts/audit_kimi3_tail.py`，实现 `tail_analysis.py`，输出使用 `outputs/m2c13/`。本批不选择新运行参数，不改 Artifact/schema、产品数值、UI 或 previews。

- 固定 `ir/ops/layernorm.py` 的原生 RMSNorm 先将输入转 FP32 计算方差，最后返回原输入 dtype；权重 dtype 不决定最终输出 dtype。这是原生实现的存储契约，不是所有 provider 的计算精度证明。
- `ir/op.py` 的 eager 分派在优先级为空时使用 native；非空时按 provider 支持和参数条件选择，过滤后可能追加 native fallback。启动默认优先级及编译 lowering 未核验，不能断言实际执行 native。
- 复用 C8 的 CUDA batch-invariant GEMM 证据，补齐 `linear_batch_invariant → mm_batch_invariant → matmul_persistent`：输入/权重同 dtype、无输出覆盖时返回输入 dtype。这里仅构造 BF16 条件案例，不默选 batch-invariant，也不推广至其他 GEMM。
- 条件链为 BF16 输入/权重、上述 GEMM、modular-finalized 专家出口、native RMSNorm、up GEMM、BF16 shared 分支及普通 TP=1 合并。全部前提满足时可得到 BF16 尾部案例；monolithic/deferred、未选 norm/linear、未知生产端仍保留 null。案例均 `selected=false`，内部 GEMM 累加精度仍未知。

这补充了可追溯的条件证明，**不增加默认模型已闭合的 MoE 输出数**：92 个仍未知，AttnRes 条件闭合仍 95/187。下一步核验实际 norm provider/初始化优先级、具体专家 backend 准入以及其他线性分支，再决定能否形成实现无关的精度结论；不把案例前提静默写入 profile。

新增 2 份固定 Apache-2.0 源码，`evals/m2/tail_sources.json` 含 3 项（复用 LICENSE）；来源白名单 260 项，旧收据与 zip 不变。`scripts/tail_sources.py` 默认离线验证，缺失时显式 `--fetch` 仅恢复固定 blob，不执行上游源码。

正式产物 `outputs/m2c13/final/`：JSON 780198 B，SHA-256 `b812c7f63fd8093a71da79951df6d8ca977feb5e8cab3f9ea603f99ffa6c4dfc`；CSV 762984 B，SHA-256 `8c04405791d0f59dcb1fbc64e54024883d7e8a2660178da75ae62d80549c2e39`。报告含 92 个条件案例，不是 92 个实际已验证的 MoE 输出。

完整 `make preflight M0_REPORT_DIR=outputs/m2c13/preflight_final` 退出码 0：832 项测试通过（新增 32 项，221.74 s），Ruff/92 文件格式、mypy/62 文件、311 个原来源哈希及 695 项 M0 核验通过；日志 `outputs/m2c13/preflight-final.log`。补充收据 3 项离线核验通过，final/repeat JSON/CSV 字节一致，CSV 全字段回读通过。C5 产品 JSON/CSV、RI-A12 HTML、C11/C12 JSON/CSV 哈希未变；不改 UI、产品契约/CLI/profile 或预览。无新增 GPU、浏览器、人工图审、Profiling 或远端 CI 验证。

## C14：RMSNorm 注册/初始化与专家准入框架

2026-12-11 沿 C13 继续执行。独立开发入口 `scripts/audit_kimi3_dispatch.py`，实现 `dispatch_analysis.py`；输出 `outputs/m2c14/final/` 的 JSON/CSV。本批是固定运行时源码的策略审计，不接收 Artifact、不探测本机 GPU、不选择模型部署配置，也不修改 C13 历史报告或产品数据。

### 本批结论

- CUDA 默认顺序：`backend == inductor` 且编译 mode 非 NONE 时为 `[native]`；否则 `[vllm_c, native]`。`VLLM_USE_OINK_OPS` 可前置 oink。用户顺序在前，平台默认去掉已出现项后追加；顺序不是最终选择，还需注册支持性及参数准入检查。
- 初始化链已核验：`WorkerBase.__init__ → ir_op_priority.set_default → _iter_op_priorities → current_platform.import_ir_kernels → vllm.kernels` 注册实现，再交给 IR 的过滤/分派。`set_current_vllm_config` 本身不是安装优先级的入口；同名 hw_agnostic RMSNorm 不是此次 K3 已核验的 IR 路径。
- `vllm_c` 要求 variance_size 无覆盖、权重与输入 dtype 相同（或无权重），输出显式按输入 dtype 分配；与 native 一样，可在调用成功前提下证明输出存储类型保留。该结论不证明 kernel 内部精度或任意输入可执行。
- OINK 另需设备 capability 和外部算子注册，以及 shape/stride/weight 等准入；包装层直接返回外部结果的 `view_as(x)`。view_as 不是 dtype 转换，不能证明 OINK 输出 BF16，保留未知。
- MoE oracle 按候选类执行 `is_supported_config`，auto 遇首个支持类返回；显式请求失败会报错，构建工厂还会二次校验。抽出 13 类准入检查：设备、act_and_mul、激活、量化、并行、monolithic hash routing、decomposed 要求、路由方式、router logits dtype、hidden_dim、activation_format、batch invariance、LoRA。
- 特别是 C13 的 batch-invariant GEMM 案例，也必须满足专家类的 batch-invariance 准入；它从来不是“已有可运行部署”。本批不宣布任何具体专家类通过所有准入，不将候选顺序当作后端选择。

### 边界与下一步

报告提供 8 个 CUDA 默认顺序案例和 3 个 provider 的 BF16 输入条件契约，全部未选择；不增加默认模型已闭合的 MoE 输出数（仍 92 个未知），不改变 AttnRes 的历史 95/187 条件结论。下一步逐个核验候选专家类的设备/shape/路由/batch-invariance 准入与返回缓冲区，优先缩小可用分支；编译 lowering、外部插件和其他线性实现仍单列未知。不是 M2 全量完成或 GPU/数值等价验证。

新增 11 份固定 Apache-2.0 源码，收据 `evals/m2/dispatch_sources.json` 共 12 项（复用 LICENSE），逐文件白名单 271 项；原源码字节、旧包与旧收据不改。`scripts/dispatch_sources.py` 离线核验，缺失时显式 `--fetch` 仅恢复固定 blob。

### C14 本批交付与验证

正式 JSON 15785 B，SHA-256 `363d82234fa81aefbd66c62be79c606f686ef1e870c97dcc157c0fdfdccd7ebe`；CSV 15757 B，SHA-256 `4916c677499a86fc09401649dbf6787351747112e15b6df3896fdce8a8ffc0f2`。final/repeat 逐字节相同，CSV 全字段回读通过。完整 `make preflight M0_REPORT_DIR=outputs/m2c14/preflight_final` 退出码 0：856 项测试（新增 24 项，233.10 s）、Ruff/97 文件格式、mypy/66 文件、311 个原来源哈希与 695 项 M0 核验通过；另核验补充来源 12 项，日志在 `outputs/m2c14/preflight-final.log`。C5 产品 JSON/CSV、RI-A12 HTML 和 C13 JSON/CSV 哈希不变。无 GPU、浏览器、人工图审、Profiling 或远端 CI 验证；具体专家准入及 M2 全量仍待完成。

## C15：TRTLLM 候选专家类首批核验

2026-12-13 沿 C14 对首个候选族逐类核验：`TrtLlmMxfp4ExpertsMonolithic`、`TrtLlmMxfp4Mxfp8ExpertsModular`、`TrtLlmMxfp4ExpertsModular`。独立实现 `trtllm_analysis.py`，入口 `scripts/audit_kimi3_trtllm.py`，产物 `outputs/m2c15/final/`。不探测 GPU、不修改 profile，不将候选族审计当作后端选定或全模型验证。

### 准入与输出结论

- 三类共同要求 CUDA、设备 capability family 100 及 FlashInfer 可用；SITU 另需 FlashInfer 的 SITU 支持，不能仅凭安装了库就判定可用。三类均继承 `_supports_batch_invariance=False`，所以 **C13 的 batch-invariant 案例不能选这三类**；关闭该模式只移除这一个排除项，不证明其他条件成立。
- monolithic 支持 `(kMxfp4Static, None/kMxfp8Dynamic)`，并行要求无 all2all kernels、无 EPLB、DP≤1，路由限 DeepSeekV3/Renormalize/RenormalizeNaive；继承不支持 hash routing，且 require_decomposed 会被通用门禁排除。未把这些条件静默套入实际 KIMI 层。
- modular 两类分别只接受未量化激活 key 和动态 MXFP8 key；routing/parallel 方法返回 True，但仍受设备、激活、format、LoRA 等通用门禁限制。它们声明 PaddedStandard，monolithic 为 Standard。继承 shape 谓词 True 不是外部 kernel 对任意 shape 的执行保证。
- monolithic 非 deferred 时显式分配 BF16 目标，转换函数检查返回的 shape/dtype/device/data_ptr 与目标一致；成功返回时可证明 BF16 存储类型，不证明内部累加精度或执行成功。该证明仅针对本类，不追溯改写 C12 对未知 monolithic 类的保守结论。
- modular 向外部调用传入 caller 的目标缓冲区；未证明 caller dtype 时输出仍未知。deferred 返回路由级结构，不是已归并 token 输出，不能借非 deferred 的 BF16 目标推断精度。

案例中 activation_key 的 `null` 表示未知，`unquantized` 才表示上游 None 激活量化 key。排除条件一旦命中则 `admissible=false`；未命中仍为 null，从不写 true。所有案例 selected=false，不增加默认模型已闭合的 MoE 输出数（仍 92 个未知），产品/旧报告/UI 不改。

新增 1 份固定 Apache-2.0 源码，`evals/m2/trtllm_sources.json` 含 2 项（复用 LICENSE），白名单 272 项；旧收据/zip 不变。`scripts/trtllm_sources.py` 默认离线核验，显式 `--fetch` 仅恢复固定 blob，不执行源码。审计复用 C12 来源收据。

下一步将真实 KIMI routing/configuration 绑定到排除条件，并核验后续 DeepGEMM/Marlin/Humming 候选及 prepare/finalize 输出链；不因 TRTLLM 在 batch-invariant 下被排除而宣布普通模式不可运行。

### C15 首批交付与验证

正式 JSON 14507 B，SHA-256 `8c3645432082a677ddfe929cd889a961ec6afbabc400e7a195bd8ae43b6cbf3e`；CSV 14455 B，SHA-256 `39e13148f20634eb7c0253ca0d8922ab8ce01697e9cb536979ab9da356d3d7ee`。final/repeat 字节一致，CSV 全字段回读通过。完整 `make preflight M0_REPORT_DIR=outputs/m2c15/preflight_final` 退出码 0：886 项测试（新增 30 项，258.14 s）、Ruff/102 文件格式、mypy/70 文件、311 个原来源哈希、695 项 M0 核验通过；另验证补充来源 2 项，日志 `outputs/m2c15/preflight-final.log`。C5 产品 JSON/CSV、RI-A12 HTML、C14 JSON/CSV 哈希不变。未做 GPU、浏览器、人工图审、Profiling 或远端 CI 验证；不关闭 M2。

## C16 首批：KIMI 实际构造参数绑定

本批限定固定快照、stock 非 MegaMoE 构造、无配置覆盖；独立入口
`scripts/audit_kimi3_routing.py --output <JSON> --csv <CSV>`。
复用 M0、C10 和 C15 已核验来源，无新增下载，不改变产品接口。

- 按官方配置与层规则绑定第 1～92 层：896 个专家、top-k=16、单分组、sigmoid、renormalize、SITU、latent 维度 3584。
- 普通 KimiMoE 未传 hash_indices_table，工厂默认 None，因此该路径 has_hash_routing=false；这只是消除 hash 排除项，不证明后端可用。
- GateLinear 显式输出 FP32，但工厂的 router_logits_dtype 参数未显式传入，不能把两者混为一项已填写的配置。
- 单分组且存在 correction bias 满足退化分组与缩放条件，但工厂还比较 advertised routing method；具体枚举及 router 的 monolithic 支持继续未知，不直接指定 GroupedTopKRouter 或 FusedTopKBiasRouter。
- require_decomposed_backend 取决于 expert substitution 或 router 支持性，不由 latent 输出变换的存在直接推出。
- C15 三类在 batch-invariant 前提下仍排除；普通模式仍未知、selected=false，默认 92 个 MoE 输出不回填。

产物目录 `outputs/m2c16/final/`。本批只完成构造绑定，后续先核验路由枚举/具体 router，再继续 DeepGEMM/Marlin/Humming 与 prepare/finalize；不关闭 M2，不更新 UI/历史报告/previews。

C16 验证：新增 7 项测试，全量 893 项通过；Ruff、105 文件格式、72 文件 mypy、311 来源哈希与 695 项 M0 检查通过。完整预检的 tee 因启动时目录未创建而失败，外层管道退出码 1，但所有检查完成；独立来源/元数据检查重跑退出码 0，日志在 `outputs/m2c16/source-verification.log`。两次 JSON/CSV 字节一致、全字段 CSV 回读通过；JSON SHA-256 `7d9d8fa210fd6a269de374dab44cfc204a95aaaa882eb3cc520433abb3f32b8d`，CSV `e9ecbeca903a0806e88d0b8864928e2b3801aa71704048361b819bdab4b1033f`。C5 JSON/CSV 与 RI-A12 HTML 哈希不变。无运行时执行或图形验收。

## C17：路由枚举与具体 router 闭合

独立入口 `scripts/audit_kimi3_router.py --output <JSON> --csv <CSV>`，产物 `outputs/m2c17/final/`，不重写 C16 历史报告。范围仍是固定快照的 stock、非 MegaMoE、非 CPU、无配置覆盖/注入 router/路由模拟的条件路径。

- sigmoid + correction bias + renormalize 下，group=1 返回 `DeepSeekV3`，group=None 返回 `MiniMax2`。工厂要求退化前后枚举一致，因此当前 KIMI 不能退化，使用 `GroupedTopKRouter`，kernel routing method 为 `DeepSeekV3`；这不是模型身份或具体 kernel 已选的声明。
- `GroupedTopKRouter → BaseRouter → FusedMoERouter` 继承链无相关属性覆盖，基类 `supports_monolithic_kernels=True`，kernel 方法取自身 routing method。用 AST 只读核验继承/无覆盖，不导入或执行上游源码。
- TRTLLM monolithic 的路由枚举谓词接受 `DeepSeekV3`，但设备、SITU、量化、shape、并行等其他准入仍未知。
- `require_decomposed_backend` 仍受 expert substitution 控制；无 substitution 时 false，有时 true，尚未核验该构造时默认保持 null。latent transform 不能代替这项证明。
- 普通候选保持 admissible=null、selected=false，默认 92 个 MoE 输出仍未知；不改产品 schema/profile/CLI/指标/UI/previews，不关闭 M2。

新增 5 份固定 Apache-2.0 源码，复用 LICENSE 共 6 项 `evals/m2/router_sources.json` 收据，来源白名单 277 项；旧收据/zip 保持不变。恢复入口 `scripts/router_sources.py --fetch`，默认不带参数只做离线核验。下一步核验 expert substitution 默认构造及 DeepGEMM/Marlin/Humming 候选，之后继续 prepare/finalize 链。

C17 验证：完整预检退出码 0，905 项测试通过（新增 12 项）、Ruff/110 文件格式、mypy/76 文件、311 来源哈希和 695 项 M0 核验通过，日志 `outputs/m2c17/preflight-final.log`；补充 6 项来源离线验证通过。final/repeat JSON/CSV 字节一致且全字段 CSV 回读通过。JSON SHA-256 `fde3ab2074c2205c465c41ac57bcc13cdf63e8fdff07b638a66b1713f280d9c5`，CSV `43f5b51929863a572a6f183df83945917870543c4ff467a5f3fc73161797ba9e`。C16 JSON、C5 JSON/CSV、RI-A12 HTML 哈希不变，无新增 GPU/浏览器/人工图审/Profiling 验证。

## C18：substitution 声明与 DeepGEMM FP4 首批准入

独立入口 `scripts/audit_kimi3_expert_gate.py --output <JSON> --csv <CSV>`，产物 `outputs/m2c18/final/`，保留 C17 历史报告。

- 解析器先查 text/root 的 approximate_experts，再查 root compression_config.transform_config.expert_substitution；两类均未声明时返回 None，make_expert_substitution 随即返回 None。固定配置两类均缺失，因此在运行时不注入/覆盖这类声明、保持 C17 router 的条件下，92 层 substitution_present=false、require_decomposed_backend=false。此结论是无覆盖条件证明，不检测部署实际配置。
- 对声明非空或显式空容器不直接推断是否生成 substitution，保留未知；冲突单独标记。本批不是替代专家配置解析器，不执行该功能。
- Oracle 的 DEEPGEMM_MXFP4 映射到 DeepGemmFP4Experts，激活 key 为 kFp8Dynamic128Sym。类要求 kMxfp4Static 配对该 key、act-and-mul、PaddedStandard；支持 SITU/SILU/SWIGLUSTEP。
- 设备条件为 is_deep_gemm_supported() 且 capability family 为 100 或 120；两种 FlashInfer NVLink 并行模式被排除；继承不支持 batch-invariance。未命中这些排除项仍 admissible=null、selected=false，不能用于 C13 batch-invariant 条件链。
- apply 中 FP8 view/重新量化不证明最终输出/累加 dtype；其最后向 caller output 调用 unpermute/reduce，具体生产者与 helper 仍待核验。默认 92 个 MoE 输出不回填。

新增 2 份固定 Apache-2.0 源码，复用 LICENSE，共 3 项 `evals/m2/expert_gate_sources.json` 收据，白名单 279 项。离线核验 `scripts/expert_gate_sources.py`，显式 `--fetch` 恢复固定 blob。旧包/收据、产品接口/指标、UI/预览不改，不关闭 M2。下一步推进 Marlin/Humming 准入及 prepare/finalize/output producer，不重新选择已采纳 profile。

C18 验证：完整预检退出码 0，919 项测试通过（新增 14 项），Ruff/115 文件格式、mypy/80 文件、311 来源哈希及 695 项 M0 检查通过；日志 `outputs/m2c18/preflight-final.log`，补充 3 项来源离线核验通过。两次 JSON/CSV 字节一致、CSV 全字段回读通过。JSON SHA-256 `4ba632103295fb8f0495414a8ddf0434c38d4c1076209fd1fe99535793b53410`，CSV `03d89f2c668be6f78f0f3b89155dcdd0a918d8a7a27d7deecabf2ec2b8bb0513`。C17 JSON、C5 JSON/CSV、RI-A12 HTML 哈希不变；无 GPU/浏览器/人工图审/Profiling 验证。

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
