# M2-F02 KDA 卷积与索引产品接入规格

2026-12-21 · 用户已整组采纳 F02-D01～D05。F02-A 接入独立配置，F02-B 实施区域计费，F02-C 验收。上游依据见 [M2 分析规格](M2_MODEL_ANALYSIS_SPEC.md) 的 C6～C9、F01 第四批和 [C5 接入规格](M2_RUNTIME_INTEGRATION_SPEC.md)。

## 1. 目标与决策

在一个显式分析计划中，对固定 KIMI 3 单请求单步文本 Decode 的 69 个 KDA 层，计入卷积边界和递推对相同 packed 数据与索引的读取。计量单位为 B/单步，即本场景每个输出 token 的逻辑访问字节。只统计每次调用的边界有效数据，排除重复加载、缓存命中、事务、padding lane 和 host/device staging。保留原算子图、算术量和容量，完整池、临时峰值、HBM 流量、带宽及预测时延均不在范围内。

| 已采纳项 | 实施方案 | 影响 |
| --- | --- | --- |
| F02-D01 显式启用 | 沿用现有 `--runtime-profile` 入口，新增独立、版本化的固定 profile、plan 和规则版本 | 旧默认、C5 和历史审计不迁移，不添加 CLI 参数 |
| F02-D02 条件 | 第一批只接入第 2 节整组条件。显式新计划缺条件或矛盾则拒绝。旧计划继续保留未知 | 不按模型名、设备探测或默认 dtype 自动选值 |
| F02-D03 区域 | 用卷积子树 11 个算子及同级状态写回组成一个记账区域，精确替换旧 product 计划 | 输入转换在 kernel 外，独立判断是否产生副本 |
| F02-D04 交界 | 同批更新递推对 packed Q/K/V 与索引的读取宽度，复用既有归属 | 每次调用各计一次，其他递推未知项保持原状 |
| F02-D05 验收 | 独立公式、负例、69 层对账、历史兼容、离线报告和单独人工审阅 | 不自动刷新 previews，不继承 RI-A12 签核 |

## 2. 条件如何进入产品

新 profile ID 为 `kimi3.decode.unsharded.kda_conv.v2`，plan 为 `kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_v2`。F02-A 沿用 `m2-resource-2-kda-baseline`，仅在 F02-B 新计费规则生效后采用 `m2-resource-3-kda-conv`。维持 Artifact `0.1.0-draft.1`。若需扩充序列化结构，先单列契约评审。

- 以 C5 profile SHA-256 `1386741701a3c7b77e395865516061a22e18584ef4c8480fc1b7491a00b5d4ff` 为比较基准。新文件独立计算哈希。保持模型 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`、vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`、B=T=1、TP=PP=DP=1、EP 关闭、KDA Triton、SD、BF16 卷积状态、FP32 递推状态和有效正 slot。S、目标 Token/s 继续走既有场景校验。
- 新 profile 显式设定 `moe_backend=marlin` 与 `state_index_dtype=int32`，新增两个固定条件标识，建议为 `activation_case=k3_f01_eager_marlin_v1` 和 `index_case=v1_gpu_non_align_decode_v1`。条件标识应绑定有版本的完整条件清单和来源摘要。原 C5 的两个空值保持原样。不得把 Marlin 说成卷积本身的必要条件，它仅限定本批采用的跨层证明。
- 激活条件沿用 F01 第四批的全部前提，包括固定 torch 2.14.0、普通输入和 BF16 加载、无在线量化覆盖、CUDA SM100 家族、eager、无 autocast、非 batch-invariant、普通未量化 CUDA 线性、无自定义分派或 OINK、普通非 MegaMoE、Marlin MXFP4 W4A16、NoDPEP Standard、合法重排和匹配缓冲、无 LoRA/hook、FP32 top-k 权重、正常 finalize。按 F01 逐层核验输入与共享分支、92 条 delta 和 187 个消费调用的参数存储条件。再以 C8 逐层验证 KDA 投影和原始 packed 输入宽度。F01 的输出不能独自证明 KDA 投影类型。
- 索引条件独立取自 C7 的 V1 GPU runner、PCP=1、非 align、普通非投机纯 Decode，排除混合请求、恢复槽和无效 slot。仅绑定 `decode_conv_indices`，不得把 slot mapping 或 kernel 内部转 INT64 的操作解释为索引存储宽度。固定 `kda.py` 1500～1530 将同一切片传给两个 kernel。
- 复用构建器内的已校验来源、参数头部与类型规则。不得从 `outputs/` 读取历史报告作为产品输入，不解析自然语言 evidence，不在构建新 Artifact 时递归调用依赖已完成 C5 Artifact 的审计脚本。建议先抽取只读条件检查，供审计和产品复用。快照、profile、源码、规则版本及选中条件须可从报告追溯。
- 建议 `scenario` 和 `build-kimi3` 同步识别新身份。固定设置按键、值、类型严格校验。未知版本、冒用旧哈希、计划错配、显式前提冲突、结构或绑定不一致均失败且不发布半成品。缺失可选权重头部且现有加载器允许时，保留对应读取未知。不得以普通计划回退掩盖错误。既有必需来源缺失仍按原规则拒绝。

## 3. 区域与唯一归属

令 A 为真实 KDA 层的 `attention`，C 为 `A.convolution`。层号由配置映射到零基 IR，验证 69 个 KDA 和 24 个 MLA，不能按连续区间猜测。区域成员为 C 下 `qkv_stack/input_cast/window/product/sum/sigmoid/silu/history_shift/q/k/v` 和 `A.conv_history_write`。共 12 个叶节点。保留控制边和数学计数。区域的逻辑范围包含转换判断，kernel 的流量范围从转换后输入开始。

令 N=3HD，L=HD，W 为卷积宽度。每个方向单独校验覆盖区间。下表的数值只对第 2 节条件成立。

| 边界 | 唯一归属叶节点 | 逻辑数据与公式 | 每层 B |
| --- | --- | --- | ---: |
| 输入读 | C.qkv_stack | A.q_proj.out、k_proj.out、v_proj.out 各 L 个 BF16，按 Q/K/V 顺序覆盖 [0,N) | 73,728 |
| 历史读 | C.window | A.conv_history.before，2N(W−1) | 221,184 |
| 索引读 | C.window | runtime-only state_indices，1 个 INT32 | 4 |
| 权重读 | C.product | C.weight，三个头部核验后 4NW | 589,824 |
| 历史写 | A.conv_history_write | 原地更新 2N(W−1) | 221,184 |
| packed 写 | C.q、C.k、C.v | 各自输出视图对应连续 L 元素区间，各 2L，共 2N | 73,728 |

- `qkv_stack` 归属三片输入读取，三片同属原始 packed 输入的逻辑范围。完整投影有 49,376 元素，QKV 仅 36,864 元素。不得额外收 stack、split 或重排副本。BF16 原输入与状态同类型时，`input_cast` 的独立转换读写为条件零。其他类型或未知输入不得套用此零值，后续若支持异型转换需另记原输入读和转换目标写，且 kernel 仍读转换后的数据。
- `empty_like(mixed_qkv_ns)` 在转换前分配 packed 输出，其存储类型取原投影。Q/K/V 各归属一次写入同一 packed 缓冲的不同区间，不能再按 SiLU 或三个 slice 收一次写入。不得将三个逻辑视图视为三次独立分配。逻辑 Tensor 的存储标注须与实际物化一致，未证明独立物化的中间量不填物理格式。无独立访问的内部叶节点只在明示区域条件下记零。
- 只移除 C.product 旧计划，先比对旧计划输入、输出、参数 ID 与头部依据。权重未知时也不能从旧小计或容量补出字节。历史读写共用 `A.conv_history.storage`，核对前后角色、SD 布局、BF16 与唯一别名。写回在 C 之外，C 子树的写仅 73,728 B，合并 sibling 后区域写才是 294,912 B。只由父级按直接子节点汇总。
- 递推区域保留原 33 个成员和旧计划替换白名单。仅将 `q_l2.cast`、`k_l2.cast`、`error` 的 packed 读取分别补为 2L，`state_float` 的索引读取补为 4。其余 raw_g、raw_beta、out 保持未知。共享索引在两次调用各读一次，写出 packed 和下一调用读取 packed 也分别计费。不得多计投影写入或索引构造成本。
- `access_regions.py` 当前硬编码 FP32 递推状态、state_float 和 a_exp/gate_bias。建议共用成员/边/区间/互斥校验，按可信区域类型分派独立的状态、索引与替换规则。禁止直接放宽全局校验。核对每一片的起点、长度、顺序、终点、宽度和方向。任一冲突整批失败。新公式引用和 evidence 只用于新计划，旧报告原样可复现。

## 4. 独立验收数值

以下为规格推导的预期值，F02-B 固定输入实算已对照。固定 H=96、D=128、W=4。

| 口径 | 每层 B | 69 层 B |
| --- | ---: | ---: |
| 卷积区域读取 2NW + 4NW + 4 | 884,740 | 61,047,060 |
| 卷积区域写入 2NW | 294,912 | 20,348,928 |
| 减去已收权重 4NW | 589,824 | 40,697,856 |
| 卷积新增读取 2NW + 4 | 294,916 | 20,349,204 |
| 递推新增读取 2N + 4 | 73,732 | 5,087,508 |
| 两区域净新增读取 | 368,648 | 25,436,712 |

对固定 C5 原产物，根逻辑读取已知小计预计从 478,226,304 到 **503,663,016 B**，写入从 434,110,464 到 **454,459,392 B**。两者仍为 incomplete、value=null。驻留小计保持 493,817,728 B，其中有效状态 449,372,160 B。保留 138 个指定额外副本条件零。只在本节范围内比较增量，禁止给根直接加常量。

## 5. 实施与验收顺序

1. F02-A 条件与兼容。锁定新旧 profile/plan 配对、来源清单及失败语义。先验证显式配置、条件缺失、未知值、篡改和旧默认/C5 字节兼容，不提前发布新资源结论。
2. F02-B 区域与计费。独立小例 H=2、D=4、W=4 应得区域读 580、写 192、旧权重 384、递推新增读 52，两区净增读 248 B。覆盖区间重叠、尾部缺失、片序错、额外消费者、跨层权重、错误 dtype、状态别名断开、遗漏 sibling、重复区域、计划错替换、缺头部、未知 cast 及索引冲突。未知不能变成零。
3. F02-C 真实图验收。核对 69×12 个卷积成员和 69×33 个递推成员不重叠，24 个 MLA 不纳入。将第 4 节逐项与叶、父、根核对。改变速度目标及合法历史长度不改变单步边界量。旧默认、C5、新计划分别重建并比对，JSON/CSV 重复导出和全字段回读，离线 HTML 数据一致性、浏览器交互与新报告人工审阅，完整 preflight。产物使用 `outputs/m2f02/` 分批子目录。

2026-12-21 已完成规格基线检查。在 `outputs/m2c5/fused_access/` 的原 JSON 和节点 CSV 中核对 69 个子树均为 11 个算子、写回父级、前后状态别名、三个输出的递推消费者以及每层旧权重小计 589,824 B。独立代入小例和真实配置核算预期差额。新计划的配置测试见下节，区域计费与人工验收尚未执行。

## 6. F02-A 配置与兼容层

当前命令见 [开发文档](DEVELOPMENT.md#f02-b-显式卷积配置与区域计费)。不传 profile 仍走 C3，原 profile 仍走 C5。C4 独立审计只接受原 profile。新 profile 不改已有两个入口的参数、错误码、输入大小限制或输出格式。

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| [kimi3_runtime_conv.json](../evals/m2/kimi3_runtime_conv.json) | 新配置的仓库原文件。实际输入按读取的原始字节计算摘要 | `aae9f75738774bbac5bdeb44bd1b42aa466fa01317ce708f5916a29bfd7126fb` |
| [kimi3_conv_conditions.json](../evals/m2/kimi3_conv_conditions.json) | 两个条件标识的语义、固定提交和补充来源收据摘要 | `18e661dc6aecd77ef46e62d73c6cb9a2876af6f20761c1a8e2438c2ca924c088` |

`scenario` 读取固定模型配置并校验 profile 与条件清单，在 `formats_and_conditions` 保留 `runtime_profile_sha256`、`case_manifest_sha256` 和案例标识，evidence 列明前提。场景生成不核验所有源码。`build-kimi3` 进一步验证 M0 收据和清单列出的 18 份补充收据及其源文件。重复路径必须摘要和大小一致。模型与运行时快照继续沿用 C5 结构。条件清单通过固定哈希引用，离线追溯需保留对应收据。

选择配置只表达运行假设。F02-A 尚未将 F01 逐层核验、C7 索引及 C8 投影证据转化为资源增量。根节点和场景注明限制。新计划仍输出 partial / not_verified，保留未知边界、原有存储字段与空 runtime_bindings。第 4 节的增量留待 F02-B 核验。

### 真实产物核对

F02-A 技术核验通过。新增 19 项专项测试，完整 preflight 共 1071 项测试通过，Ruff、格式、mypy、311 项 M0 来源哈希和 695/695 项 M0 检查通过。未执行 F02-C 图形验收。

固定 S=4096、目标 20 Token/s，使用 `outputs/m2f02/configuration/`。原 C3 和 C5 的 JSON/CSV 分别按旧输入重建并在内存中比较 SHA-256，四项与历史文件一致。新计划再次构建的 JSON/CSV 与首次写盘结果一致，JSON 规范化回读一致，独立生成的 Scenario 与 Artifact 中的 Scenario 一致。

| 文件 | SHA-256 |
| --- | --- |
| scenario.json | `1b726f0a74d4546887a417faa393436a2b7f3e3d811d0bb7d78eaccfa218d461` |
| kimi3_decode.json | `74bd65461eb561966db6a80b8ecc86744f4ab91857289533b2172ea7126c1402` |
| kimi3_decode.nodes.csv | `f7893d694cafb3034b21206db04d11be5f09df01ca64da4b5bb005508bbe3cf5` |

新计划共 18,392 个节点、511 个未支持算子。与 C5 的 98,563 条 CSV 记录逐项对照，数值、单位、状态和小计保持一致。18,954 个 Tensor 和 18,142 个 storage 仅在归一化 profile 哈希后比较，所有字段相同。临时篡改来源副本时，构建返回退出码 2，未写出 JSON/CSV。

## 7. F02-B 区域计费结果

显式 v2 计划使用 `m2-resource-3-kda-conv`。`conv_conditions.py` 校验固定来源与普通线性分派前提，`conv_proof.py` 从当前配置、IR 和头部重建 C8 前缀、187 个 AttnRes 调用、1 个 dense 与 92 个 MoE 生产端条件。Marlin 执行成功及布局有效属于条件清单中的假设。投影、消费调用或转换前提不成立时拒绝构建。可选卷积权重头部不全时只保留对应读量未知。

`conv_access.py`、`kda_access.py` 与 `access_regions.py` 共同校验同层两区域。窗口的 metadata 保留为控制边，实际索引由两次调用各计一次。Q/K/V 输入输出视图注明 BF16，未新增独立分配或填入内部累加类型。旧 product 权重经比对后替换。递推 raw_g、raw_beta、输出仍未知。

小例实算卷积读写为 580 / 192 B，扣除旧权重 384 B 并计入递推新增读取 52 B 后，净增读 248 B。真实 S=4096、20 Token/s 的 98,563 条 CSV 记录按节点和指标对照 C5。69 个 KDA 层各净增读写 368,648 / 294,912 B，24 个 MLA 层读写小计不变，非读写指标的值、单位、状态和小计均不变。根读写小计为 503,663,016 / 454,459,392 B，完整值仍为 null。C3 和 C5 重建 JSON/CSV 摘要与原件一致。v2 重复构建摘要一致。

| `outputs/m2f02/regions/` 文件 | SHA-256 |
| --- | --- |
| scenario.json | `f0aabeef913878948bbad9fe0821913d13726fa84dd922bad4da528edeb5509a` |
| kimi3_decode.json | `0b73f175d2d1673b30bdfaec432ac83dfee882b29daa2f582083e1eb9358b290` |
| kimi3_decode.nodes.csv | `fcb17cbb19b023bac27e27be8feb6d824880c0f2d6d2cefd78460c7fb50b37b8` |

当前固定场景的 JSON 回读后重新序列化、重新导出的 CSV 与原件逐字节一致，独立 Scenario 与内嵌场景一致。在内存中分别将末个 KDA 的转换物化结论设为未知，移除首层 K 投影、末层 latent up、末层 latent norm、最终 AttnRes norm 头部，五种情况均拒绝通过逐层检查。

## 8. F02-C 技术验收与人工审阅

2026-12-21 自动化验收通过。2026-12-22 用户在本次对话中明确确认代码和下列哈希对应的离线报告均已审阅通过，F02 在固定 KIMI 3 快照、单请求文本 Decode 和显式 v2 条件下关闭。人工审阅所用浏览器未指定。以下保留复核步骤。机器回执中的待人工审阅标记记录导出时状态，原文件保持不变。

### 人工审阅入口

打开 `outputs/m2f02/acceptance/report/report.html`。可单独复制该文件到本地浏览器，断网打开。SHA-256 为 `f1ac946d31117dee5251fcfcadc1a60c32440b7192ea656e6d6b15575bfabeee`。仓库中的 previews 仍为旧版。

1. 进入 Decode，选择第 0 层 KDA，展开卷积。检查 Q/K/V 三路方向、箭头、状态读写和跨模块边是否清晰，切换层号后详情应跟随当前层。
2. 可在全局检索中输入 `kimi3.decode.baseline.decode.layer.000.attention.convolution`。逐项核对下表。历史写回与卷积模块同级，卷积子树的 73,728 B 加上同级的 221,184 B 才得到区域写入 294,912 B。
3. 回到根节点，确认已知小计与未知总量可区分。切到窄窗口，检查详情抽屉、长 ID 和证据是否易读。请记录浏览器、报告哈希和审阅结论，如有异常附节点 ID。

| 相对 attention 的路径 | 需要核对的逻辑访问 |
| --- | --- |
| convolution | 读 884,740 B，写 73,728 B |
| convolution.window | 读 221,188 B，含索引 4 B |
| convolution.product | 权重只读一次，589,824 B |
| convolution.input_cast | BF16 同型条件下独立读写均为 0 |
| conv_history_write | 写 221,184 B |
| convolution.q/k/v 三个切片 | 每片写 24,576 B，递推分别再读一次 |
| recurrence.state_float | 读 6,291,460 B，含另一次索引读取 |
| recurrence.gate_bias | 已知读 49,152 B，raw_g 未知 |

截图在 `outputs/m2f02/acceptance/review-chromium/` 和 `review-firefox/`，由 `kda-chromium.json`、`kda-firefox.json` 的 `kda_boundary_checks` 按 ID 索引。截图仅供人工审阅。

### 技术验收记录

- `evals/m2/audit_f02.py` 以第 4 节固定值独立核对，不导入产品计费公式。下表三组输入均核对 69×12 个卷积和 69×33 个递推叶节点，成员无交集。其余 24 层未计入。每组均检查各叶读写、已知与未知状态、子树和祖先差额，并从 JSON 回读后逐字节复核 JSON 和 CSV。结论仅限本次边界，历史长度仍可影响其他模块。

| 目录 | 历史长度 | 目标 Token/s | 每层净增读 / 写（B） |
| --- | ---: | ---: | ---: |
| baseline | 4096 | 20 | 368648 / 294912 |
| rate | 4096 | 40 | 368648 / 294912 |
| history | 8192 | 20 | 368648 / 294912 |

- 旧默认和 C5 重建的 JSON/CSV 与原件摘要一致。v2 基准重建与第 7 节一致。两个独立导出目录 `report/`、`repeat/` 的四份文件逐字节相同。`delivery.json` 记录 600 个数据块、98,563 条指标、原始字段、展示记录、下载数据和清单哈希校验。
- Chromium 141.0.7390.37 与 Firefox 142.0.1 仅复制 HTML 断网打开。各通过 16 项交互、18 个 KDA 详情样本、JSON/CSV/HTML 下载哈希、损坏索引和缺失浏览器 API 提示。无外部请求或控制台错误。卷积视图核对 11 条内部边和 7 条边界边的箭头。旧检查误将裁剪框和装饰矩形计为节点，现按节点组计数，兼容直线和 SVG 路径。
- 完整 preflight 通过 1075 项测试、311 个来源哈希与 695/695 项 M0 检查。未修改 UI 模板、展示层、产品数值或历史交付。

### 复跑

从仓库根目录执行，先按 [开发文档](DEVELOPMENT.md#f02-b-显式卷积配置与区域计费) 准备 regions 和 C5 基线。使用新的空目录，保留上次验收原件。浏览器按 [复现文档](REPRODUCIBILITY.md#可选浏览器功能验收) 隔离安装。

```bash
D=outputs/m2f02/acceptance-rerun
for spec in baseline:4096:20 rate:4096:40 history:8192:20; do
  IFS=: read -r name history rate <<< "$spec"
  .venv/bin/model2hardware build-kimi3 --runtime-profile evals/m2/kimi3_runtime_conv.json \
    --history-tokens "$history" --target-tokens-per-second "$rate" \
    --output "$D/$name/kimi3_decode.json" --nodes-csv "$D/$name/kimi3_decode.nodes.csv"
done
.venv/bin/python scripts/export_m3.py outputs/m2f02/regions/kimi3_decode.json --output-dir "$D/report"
.venv/bin/python scripts/export_m3.py "$D/baseline/kimi3_decode.json" --output-dir "$D/repeat"
.venv/bin/python evals/m2/audit_f02.py "$D" --output "$D/scenarios.json"
.venv/bin/python evals/m3/audit_delivery.py "$D/report" --output "$D/delivery.json"
for browser in chromium firefox; do
  .browser-venv/bin/python evals/m3/browser_smoke.py "$D/report" --browser "$browser" --result-json "$D/smoke-$browser.json"
  .browser-venv/bin/python evals/m3/browser_interaction.py "$D/report" --browser "$browser" --result-json "$D/kda-$browser.json" --screenshots "$D/review-$browser"
done
make preflight M0_REPORT_DIR="$D/preflight"
```
