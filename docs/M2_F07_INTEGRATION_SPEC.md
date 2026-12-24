# M2-F07 · 激活访问与临时存储产品接入规格

2026-12-24 · **用户已整组采纳 F07-D01～D05。I04 已接入 69 层 KDA 与 24 层 MLA 条件激活访问，见第 10 节。第 7～9 节保留 I01～I03 基准。** I05 离线技术核验及融合基准人工审阅通过，见第 11 节。现有 v6 和已签核报告保持原样。

目标是让使用者在 KIMI 3 单请求、单步文本 Decode 的节点详情中，查到当前条件下新增的激活读写、发生位置及仍未知的费用。下文的数值均为静态条件推导，未做 Profiling。

## 1. 已采纳决策

| 编号 | 建议 | 需要接受的边界 |
|---|---|---|
| F07-D01 | 仅由现有 `--runtime-profile` 显式选择 v7，继承完整 v6 条件和来源链 | 默认和旧计划不迁移。v7 只覆盖第 2 节的单行路径 |
| F07-D02 | 提供两份互斥的固定 v7 配置，分别假设 MLA 的 sigmoid 融合或单独物化。首份用作验收基准 | 两份均采用分投影和 MoE 直接归约。无自动选择、无混用，不依据 eager 猜测编译结果 |
| F07-D03 | 在已有叶计划增补激活访问，KDA 复制归递推出口，隐藏行选取归最终 Norm 入口。逐事件对账，父级只汇总一次 | 不增语义算子，不改已有计算或权重、缓存、状态、寻址费用。完整读写未知时只增已知小计 |
| F07-D04 | 节点说明标明条件、范围和排除项。临时存活样例保留在开发审计，产品不增容量或峰值指标 | 局部样本不进入驻留量、带宽或硬件总容量。保留未知、不支持和不完整标识 |
| F07-D05 | 分配置、跨层与首尾、MoE、Attention、离线验收五批实施 | 两份配置都做数据核验。仅融合案例的基准 HTML 提请人工审阅，其他案例不继承该签核 |

## 2. 配置与证据

### 2.1 显式入口

保留 scenario、build-kimi3、validate 和离线导出流程，不改 CLI、Artifact schema、CSV 列、256 MiB 输入上限或 UI。两案按下表选择。

| 项目 | 融合案例 | 单独物化案例 |
|---|---|---|
| evals/m2 下 profile 文件 | kimi3_runtime_activation_fused.json | kimi3_runtime_activation_materialized.json |
| profile ID | kimi3.decode.unsharded.activation_fused.v7 | kimi3.decode.unsharded.activation_materialized.v7 |
| plan ID | kimi3.decode.vllm_0_34_0.latent_mla.activation_fused_v7 | kimi3.decode.vllm_0_34_0.latent_mla.activation_materialized_v7 |
| mla_sigmoid_case | fused | materialized |

两份配置均保留 v6 原有的 `activation_case` 等全部值，另加 `activation_access_case=k3_single_row_split_mla_direct_marlin_v1` 和表列的 `mla_sigmoid_case`。用一份 `evals/m2/kimi3_activation_access_conditions.json` 记录两案条件、v6 锚点及来源摘要。I01 对两份 profile 和条件文件分别固定原始字节摘要，配置、ID、plan 与案例严格一一匹配。缺项、多项、类型错误、错配或篡改均拒绝，失败不输出部分结果或静默退回 v6。

### 2.2 固定证据与适用条件

- KIMI 3 快照 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。父配置 `kimi3_runtime_hybrid.json` 的 SHA-256 为 `ffacfa590a3ee04e9abc287bc5fb6c1df9c48260c637a61e4d3408d6d20cc074`，`kimi3_hybrid_conditions.json` 为 `b4b433369016c0d2d50d90ab11d95a567a3620f9942e80223664059c30b7e451`。
- 沿主仓库 `docs/M2_F06_INTEGRATION_SPEC.md` 第 2 节递归验证旧条件。按 `docs/M2_F07_ACTIVATION_SPEC.md` 第 6～11 节逐文件核对来源、commit、摘要与引用范围。包括 `mla_activation_sources.json`（SHA-256 `2d9a21a5362c406b031c156bcfede08f1aacd98c0fe708a48ad63969d4bde5a1`）和线性层、量化分派、模型、运行时、专家及输出相关收据。复用同一版本文件，冲突拒绝。I01 给出完整清单，报告可追溯至 profile、条件、源码与规则版本。
- 延续 v6 的单设备 SM100、TP/PP/DP=1、无 SP、有效单行纯 Decode 和 greedy。直接文本查表，普通 BF16 eager，无在线量化覆盖、投机、额外嵌入、辅助采集或专用 Decode。S=0 仅为公式边界，不推断实际调度或存在上一生成 token。目标速率不决定物化方式。
- KDA 采用合并投影、Triton 递推、连续 core 和原位门控 Norm。MoE 采用 Marlin W4A16、NoDPEP Standard、直接写归约目标、CUDA SiTU 与 vllm_c RMSNorm。要求目标对象身份成立，不能由 NoOP 名称推断无复制。排除独立复制对照。
- MLA 采用 NoPE、单 rank Triton。模型传递辅助流，普通 MXFP4 配置的线性层使用 UnquantizedLinearMethod，单行低于 512 行阈值，QKV 与 gate 分两次投影。门控函数具有独立编译装饰，故提供两案。两次调用不证明实际并发或执行成功。
- 产品只从快照、配置、IR 和已核验的原计划推导。禁止依赖 outputs、导入开发审计结果、运行上游源码、探测 GPU 或递归生成旧 Artifact。F07-G 的四场景摘要白名单仅用于验收，不限制产品支持的合法 S 或速率。

## 3. 计费归属与状态

### 3.1 条件增量

以下为 B/单请求 Decode 步。V = 7168 × 2 = 14336 B。事件数按 F07-G 归属项统计，单项可含多个字段。最后两行二选一。

| 区域 | 事件 | 新增读 | 新增写 | 归属 |
|---|---:|---:|---:|---|
| AttnRes | 187 | 16930816 | 5347328 | 每次调用的 cast_back |
| Embedding 与隐藏行选取 | 2 | 14336 | 28672 | embedding.lookup 与 output.final_norm.square |
| 首层 dense | 3 | 217088 | 217088 | gate_proj、situ.cast_back、down_proj |
| MoE | 1104 | 49647616 | 47339520 | 92 层各 12 项 |
| KDA | 483 | 6107328 | 12890304 | 69 层各 7 项 |
| MLA 融合 | 168 | 2629632 | 2608128 | 24 层各 7 项 |
| MLA 单独物化 | 192 | 3219456 | 3197952 | 每层另加 output_sigmoid |

- AttnRes 有 b 个旧块、delta 标志 d、保存标志 w 时，读 (1+b+d)V，写 (1+d+w)V。187 次调用共读块 816 次，178 次带 delta，8 次保存。第 0、12、24、36、48、60、72、84 层 pre_ffn 改指向 attention 输出，不另收复制。最后一个 FFN 由 final_attnres 消费。
- 查表只补写 V。隐藏行选取只补读写各 V。token 转换、索引、采样控制和交接不在增量中。首层 gate/up 共用投影，SiTU 内部 FP32 中间值不另计，三份权重读保留。
- MoE 每层按 F07 分析规格第 7.2 节的 12 项读写核对。原输入分别被 router、latent down 和共享投影读取。归约与共享合并分开，保留路由 logits 消费，merge 后续读取归下一次 AttnRes。
- KDA 每层按第 8 节的 q_proj、f_b_proj、recurrence.gate_bias、recurrence.beta_sigmoid、recurrence.cast_back、复制到 core、o_proj 核对。保留卷积、状态和门控归一化已有费用。
- MLA 每层按第 9.2 节的 q_a_proj、g_proj、q_norm.affine、kv_norm.affine、q_b_proj、gate_mul、o_proj 核对。前两项分别读 V，写 4224 和 24576 B。单独物化另读写各 24576 B，gate_mul 改读物化结果，保持其字节数。保留既有吸收投影、KV 和 pv。未启用的 output_sigmoid 不新增读写，也不把原未知强改为零。

### 3.2 运行时事件与旧值保护

建立内部事件清单，以完整模块路径、操作、方向和字段区分。先核对原计划的状态、单位、值、小计、别名、输入输出和消费者，再一次性合并到叶，最后沿已有父链汇总。新增同一事件两次、缺项、错层、重复覆盖或冲突时拒绝。不得直接改根指标。保留旧依据并补充条件、增量、公式与未知原因。

| 事件 | 产品归属和必须核验的结果 |
|---|---|
| 每层 runtime.copy_to_core | 归本层 recurrence.cast_back。保留递推内部读 0 的依据。独立临时输出写 24576 B，随后复制读写各 24576 B。原叶读 known 0、写 incomplete 小计 0。扩展范围后读写为 incomplete 小计 24576 / 49152 B，注明包含复制。后续门控 Norm 读 core 不变 |
| runtime.hidden_selection | 归 output.final_norm.square。原叶读写 incomplete 小计 14336 / 0 B，增加选行后为 28672 / 14336 B。须能区分选行源读和 Norm 再读。8 B 索引排除，final_attnres 仅保留自己的输出写入 |

以上 70 个运行时事件不创建新语义叶。KDA 的 69 个复制事件与已有递推出口新增项共用归属，选行使用一个独立的现有叶。融合案 1947 项对应 1878 个变更叶，物化案 1971 项对应 1902 个变更叶。每项在独立对账中仍可追踪。

非零增量仅允许叠加到核对过的 unknown 或 incomplete 方向，唯一例外是上表扩展范围的 KDA 读。unknown 从无已知部分开始记录增量，incomplete 保留旧小计再加。变更方向统一保持 incomplete、value=null，不承诺完整覆盖。增量为零的方向逐字段保持，不能把 unknown 当作已知零。新增依据与旧字段不一致时停止。仅按核验后的新计划重新生成父级说明和小计。

## 4. 展示与容量边界

- 复用现有场景条件、指标说明及公式依据。根和 Decode 标明所选门控假设、单步逻辑字节及漏项。叶能查到本次增量、原有部分、归属事件和限制。不从节点重新推算资源，不修改展示层。在报告中明确两种配置都是条件推导。
- 保持原驻留容量、权重、状态和存储别名。临时激活、锁、工作区预留不写入 resident_extras。F07-G 交接模型最大已列载荷 157696 B，S=4096 时 186 个内部事件的最大已列载荷 1938624 B。两数只用于开发对照，不相加、不乘层数、不进入产品容量。
- 保留完整临时峰值、激活总访问与物理流量未知。未覆盖辅助流时序、分配器预留、部分控制字段、排序、初始化、Mid_O 流量及实际释放。不得推导实测 HBM 带宽、E2E、TTFT 或 TPOT。

## 5. 独立验收目标

相对 v6，融合案增加读写 75546816 / 68431040 B，单独物化案增加 76136640 / 69020864 B。差额每个方向均为 24 × 24576 = 589824 B。下表为 I04 核验后的根逻辑已知小计，单位 B/步。依据是 F06-I04 的根指标和 F07-G 独立账目。

| 场景 | S | token/s | 融合读 | 融合写 | 单独物化读 | 单独物化写 |
|---|---:|---:|---:|---:|---:|---:|
| first | 0 | 20 | 137537747924 | 532963332 | 137538337748 | 533553156 |
| baseline | 4096 | 20 | 137650994132 | 532963332 | 137651583956 | 533553156 |
| rate | 4096 | 40 | 137650994132 | 532963332 | 137651583956 | 533553156 |
| history | 8192 | 20 | 137764240440 | 532963336 | 137764830264 | 533553160 |

验收程序独立从原始 v6、层类型、公式及父子关系重建两案预期，再与 F07-G、产品 JSON 和 CSV 逐项比对。四场景各核对 374 条交接和 186 个内部样本。重复基准字节一致。改变速率不改变每步数值。另测 S=5758、5759、5760、5761，保持 v6 跨页差异，激活增量恒定。两案数字差异只允许在 24 个 MLA output_sigmoid 及其祖先出现。

## 6. 实施顺序与退出条件

| 批次 | 拟用规则版本 | 本批退出条件 |
|---|---|---|
| I01 配置与兼容 | m2-resource-14-addressing-consumer | 分别固定两案来源与配置，验证场景、构建、往返、拒绝路径。指标等于 v6，明确标注尚未增加激活访问 |
| I02 跨层与首尾 | m2-resource-15-activation-boundaries | 覆盖 AttnRes、Embedding、选行和首层 dense。192 项，较 I01 增加 17162240 / 5593088 B。核对 8 次前缀替换、最终调用及选行 |
| I03 MoE | m2-resource-16-activation-moe | 较 I02 增加 49647616 / 47339520 B。验证 92 层、三路输入、共享合并和目标身份。拒绝重复归约、误收复制和重复路由消费 |
| I04 Attention | m2-resource-17-activation-attention | 接入 KDA 与两种 MLA 案例。核对 69 次复制、24 层分投影、门控差额、第 3 节叶计数与第 5 节所有小计。拒绝错误投影、复制遗漏、误加已计读取、错误区间和峰值冒充容量 |
| I05 离线验收 | 沿用 I04 | 两案四场景及重复基准数据对账。两案各导出 baseline、rate、history，Chromium 和 Firefox 核对下钻、说明、未知项及下载一致性。仅融合案 baseline 的 report.html 按完整摘要另行人工审阅 |

各批使用 `outputs/m2f07/integration/` 下的新目录，分开保存两案。逐批执行自动化测试、静态检查和离线来源核验。保证默认、C5、v2～v6 的 JSON/CSV 字节不变。保持 18392 个节点、16195 个算子、18954 个 tensor、17683 个存储、349 个 unsupported、原算术计数、空运行时绑定及 partial/not_verified。保留旧报告与 previews，不沿用 F06 签核。回退时显式选原计划或相应批次代码。

## 7. I01 配置与兼容（2026-12-24）

`runtime_profile.py` 将两份新配置分别绑定到固定 ID、原始字节摘要、精确设置集合与计划。v7 继承 v6 的条件校验和资源路径。`activation_conditions.py` 验证父配置、条件清单、来源记录及实际文件。`scenarios.py` 记录新增条件和 `activation_access_manifest_sha256`，`kimi3.py` 将同一组条件证据关联到根节点。旧方案不加载新增收据。

I01 的 `analysis.formula_version` 保持 `m2-resource-14-addressing-consumer`。融合案和单独物化案都只记录假设。基准 S=4096、20 token/s 的驻留、读、写已知小计分别为 1560602590336 B、137575447316 B/步、464532292 B/步，完整值仍为 null。I02 起按第 6 节逐批接入，第 5 节的门控差额到 I04 才会出现。

### 7.1 固定清单

| evals/m2 文件 | SHA-256 |
|---|---|
| kimi3_runtime_activation_fused.json | `a43ada97908d60c70955ae082df4076f1ff3febb3ca2a75a89aa43f534547c93` |
| kimi3_runtime_activation_materialized.json | `749252592954d095993efe80bf056ffdc2184ff5873136c1a831f6a0ccac1d46` |
| kimi3_activation_access_conditions.json | `024564c7701c3fa293504a583dbc0f5400993a0d8eea14f55d1933e42777708a` |

条件清单的 receipts 列出 M0 和 15 份补充收据的路径与摘要，proofs 按 F07-B～G 记录 37 份直接来源的行区间。补充收据共 125 条记录，含复用文件，去重为 97 个路径。合并直接引用的 M0 文件后，本批额外校验 103 个不同的运行时路径。同路径的摘要和大小必须一致。来源只读，未导入上游代码。

### 7.2 复现与核验

正式目录为 `outputs/m2f07/integration/configuration/verified/`。以下 Bash 命令在 I01 版本复现到新目录。先准备固定来源及 F06-I04 的八组 JSON/CSV。若缺少旧报告，按 F06 接入规格第 10.2 节显式选 v6 重新生成。仅独立比对脚本读取原报告。

```bash
set -e
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/integration/configuration/replay
for mode in fused materialized; do
  B="$D/$mode"
  for name in first baseline rate history s5758 s5759 s5760 s5761 repeat; do
    s=4096
    speed=20
    case "$name" in
      first) s=0 ;;
      rate) speed=40 ;;
      history) s=8192 ;;
      s57*) s=${name#s} ;;
    esac
    mkdir -p "$B/$name"
    args=(--runtime-profile "evals/m2/kimi3_runtime_activation_$mode.json"
          --history-tokens "$s" --target-tokens-per-second "$speed")
    .venv/bin/python -m model2hardware scenario "${args[@]}" --output "$B/scenario-$name.json"
    .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
      --output "$B/$name/kimi3_decode.json" --nodes-csv "$B/$name/kimi3_decode.nodes.csv"
    if [ "$name" != repeat ]; then
      .venv/bin/python evals/m2/audit_f07_configuration.py "$P/$name" "$B/$name" "$mode"
    fi
  done
  diff -qr "$B/baseline" "$B/repeat"
  .venv/bin/python -m model2hardware validate "$B/baseline/kimi3_decode.json" \
    --output "$B/roundtrip.json"
  cmp "$B/baseline/kimi3_decode.json" "$B/roundtrip.json"
done
```

`validate` 只核对结构与序列化。独立脚本从同场景 v6 重建预期的计划、配置身份与条件证据，比较完整 Artifact、独立场景和每行 CSV。不得用 v7 的输出作为原始对照。

### 7.3 数据核验结果

两种配置各 8 个场景对账通过。每案 first 为 98446 行，其余 7 组各 98470 行，合计 787736 行。两案各自的基准重导出及 validate 往返逐字节一致。无参数默认计划、C5 和 v2～v6 共七组基准的独立场景、JSON 和 CSV 与 F06-I04 原件逐字节一致。另核对 F07-B～G 六份基准报告，42 组直接证据的文件摘要与引用行区间均匹配。

| 基准文件 | SHA-256 |
|---|---|
| fused/scenario-baseline.json | `f784115e9406302dff3b0529c8360ed5e5fa78ea35bd32f2444ea5ab9b76f33d` |
| fused/baseline/kimi3_decode.json | `5e94eedf9df881b5b27bfe5f48e28a567673a456569c4449c393327c976ba14e` |
| fused/baseline/kimi3_decode.nodes.csv | `c717f703e13c5bf4babc627e7250ee756fcfacd598f6c883d003000b78faed89` |
| materialized/scenario-baseline.json | `6ee07b53c4ddf6753111dfa45d61aa04878f977b0b916f9c1bb7b91d3d45261f` |
| materialized/baseline/kimi3_decode.json | `8c93c89d687116b32a674153a360078710257cdb51c4130952f6e351d9e64553` |
| materialized/baseline/kimi3_decode.nodes.csv | `91ab2d8b1a66168cf452dfdea86aab6a9199aaccb4f0c26bfae49072553fb07c` |

I02 以本节为差分基准，按第 3 节接入 192 项。I01 不生成新 HTML，不沿用既有签核，F07、Q05 和 M2 仍开放。

## 8. I02 跨层与首尾激活（2026-12-24）

两份显式 v7 配置启用 `m2-resource-15-activation-boundaries`。I01 的配置 ID、条件和摘要保持不变。每次构建从 IR 和固定条件重建计划，未读取审计输出。

### 8.1 叶与事件

`attnres_flow.py` 提供 C9、F07-B 与产品共用的调度和边界检查。根据 93 层、每 12 层一次保存的顺序追溯 5218 个逻辑叶，检查 prefix、delta、历史块、同级写回和最终出口。`activation_boundaries.py` 校验 187 个 AttnRes 出口、Embedding、首层 dense 三项和选行，对每个收费叶分别登记读写。逻辑叶的 storage ID 保留原样，运行时改指向和合并仅决定访问归属。

`resource_analysis.py` 先解析已有区域及权重费用，再核对原单位、状态、公式与小计。读写均通过后才替换对应方向。非零增量保持 incomplete 与 value=null，原依据保存在指标假设中。零增量原样保留。若重复归属、消费者错层、别名冲突或原值不符，则终止构建。父级仍只汇总直接子节点。根和 Decode 的证据注明门控假设及尚未接入的范围。

| 区域 | 项数 | 每步新增读 B | 每步新增写 B |
|---|---:|---:|---:|
| AttnRes | 187 | 16930816 | 5347328 |
| embedding.lookup | 1 | 0 | 14336 |
| 首层 gate_proj | 1 | 14336 | 135168 |
| 首层 situ.cast_back | 1 | 135168 | 67584 |
| 首层 down_proj | 1 | 67584 | 14336 |
| output.final_norm.square | 1 | 14336 | 14336 |
| 合计 | 192 | 17162240 | 5593088 |

例如第 12 层 pre_attention 读旧块、prefix 和上一层 delta，写输出、更新后的 prefix 和新块，读写各 43008 B。随后 pre_ffn 改指向 Attention 输出，读两个块和新 prefix 共 43008 B，仅写输出 14336 B。最终 AttnRes 读 143360 B、写 28672 B。

查表的原权重读 14336 B 不变。首层 gate_proj 的读小计由权重 484442112 B 增至 484456448 B。up_proj 保留原权重读和未知写。最终 Norm 入口以 runtime.hidden_selection 标注选行，保留原有 14336 B 的 Norm 输入读，合计读写小计为 28672 / 14336 B，不含索引。各方向仍有未核验访问。

### 8.2 根指标与差分

| 场景 | 历史 S | 驻留小计 B | 逻辑读小计 B/步 | 逻辑写小计 B/步 |
|---|---:|---:|---:|---:|
| first | 0 | 1560602590336 | 137479363348 | 470125380 |
| baseline、rate | 4096 | 1560602590336 | 137592609556 | 470125380 |
| history | 8192 | 1560761842816 | 137705855864 | 470125384 |
| s5758 | 5758 | 1560602590336 | 137638560532 | 470125380 |
| s5759 | 5759 | 1560602590336 | 137638588180 | 470125380 |
| s5760 | 5760 | 1560761842816 | 137638615928 | 470125384 |
| s5761 | 5761 | 1560761842816 | 137638643576 | 470125384 |

两案数值相同。相对各自 I01 基准，共 479 个节点的 956 行指标变化，其中 477 行读、479 行写。Embedding 叶和直属模块只增写。图结构、算术、驻留和未知峰值不变。保留 349 个 unsupported 和 partial/not_verified。门控分支的费用差额留至 I04。

### 8.3 复现

正式目录为 `outputs/m2f07/integration/boundaries/verified/`。以下命令复用 F06-I04 的基准。没有 I01 历史导出时可仅用 `--from-v6` 重建 I01 预期。请勿用 I02 代码重建 I01 产物充当旧基准。

```bash
set -e
P=outputs/m2f06/integration/consumer/verified
I=outputs/m2f07/integration/configuration/verified
D=outputs/m2f07/integration/boundaries/replay
for mode in fused materialized; do
  B="$D/$mode"
  for name in first baseline rate history s5758 s5759 s5760 s5761 repeat; do
    s=4096
    speed=20
    case "$name" in
      first) s=0 ;;
      rate) speed=40 ;;
      history) s=8192 ;;
      s57*) s=${name#s} ;;
    esac
    mkdir -p "$B/$name"
    args=(--runtime-profile "evals/m2/kimi3_runtime_activation_$mode.json"
          --history-tokens "$s" --target-tokens-per-second "$speed")
    .venv/bin/python -m model2hardware scenario "${args[@]}" --output "$B/scenario-$name.json"
    .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
      --output "$B/$name/kimi3_decode.json" --nodes-csv "$B/$name/kimi3_decode.nodes.csv"
    if [ "$name" != repeat ]; then
      .venv/bin/python evals/m2/audit_f07_boundaries.py "$P/$name" "$B/$name" "$mode" --from-v6
      if [ -f "$I/$mode/$name/kimi3_decode.json" ]; then
        .venv/bin/python evals/m2/audit_f07_boundaries.py "$I/$mode/$name" "$B/$name" "$mode"
      fi
    fi
  done
  diff -qr "$B/baseline" "$B/repeat"
  .venv/bin/python -m model2hardware validate "$B/baseline/kimi3_decode.json" \
    --output "$B/roundtrip.json" > "$B/validation.json"
  cmp "$B/baseline/kimi3_decode.json" "$B/roundtrip.json"
done
```

| 基准文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `29e98a305cba7d36bf1da48c092a114352b1a24769135a3d14ccfe36650b7ca5` |
| fused/baseline/kimi3_decode.nodes.csv | `179db7d4f63883b3fae1935a85c521d606fee0e1f8dbfad36ea91f5e0cfa66d8` |
| materialized/baseline/kimi3_decode.json | `12d3875a7988d81d3e0515cf25cf06b92a2277e8bd8fbabdae44ba519abf26d5` |
| materialized/baseline/kimi3_decode.nodes.csv | `69847f32aec669c6fedb663f851ef46e61989dfd1dc3b520d5bc9557a952b83f` |

### 8.4 数据验收

两案各 8 个场景分别由 I01 和 v6 两路对账。各路每案比较 787736 行 CSV、独立场景及完整 JSON。基准的 192 个叶增量另与 F07-G 两份事件清单逐项核对。两案各自的重复基准、validate 往返一致。默认、C5、v2～v6 七组基准与原有场景和 JSON/CSV 逐字节一致。

提取共用调度后，F07-B 四场景与重复基准的独立审计逐字节复现，每场景 187 次调用对应 5218 个唯一叶。I03 从本批两案分别增补 MoE 的 1104 项。未生成新 HTML，I05 再单独验收。F07、Q05 和 M2 仍开放。

## 9. I03 MoE 激活访问（2026-12-24）

仅显式 v7 两案采用 `m2-resource-16-activation-moe`。单步单行、Marlin Standard 直接归约和调用方目标同一对象均来自固定条件。F07-C 另列的复制案例不适用于本计划。不能仅凭 NoOP 名称推断同一对象。

### 9.1 归属与去重

`moe_flow.py` 复用 F07-C 的数据流检查和两种访问计划。`moe_boundaries.py` 只接入直接写目标的案例。逐层核对 59 个叶的原读写、父级与存储关系，在 12 个叶上增加激活读写。每层新增读 539648 B、写 514560 B。

- 路由投影、latent 降维、共享分支各读一次原输入。只新增 logits 的生产写，原路由消费、校正偏置、索引和权重费用保留。
- 路由和共享分支各由 gate 投影承担合并的 gate/up 激活访问。权重仍各自计费。16 槽 down 包含融合加权，combine 读 114688 B，直接写 7168 B。随后接 RMSNorm 和升维。
- 合并读两行并写一行。下一次 AttnRes 已在 I02 计入消费。拒绝额外复制、重复归约、错误分支和旧费用冲突。内部物化、完整流量与实际临时峰值仍未知。

### 9.2 结果与核验

相对 I02，两案各增加读 49647616 B、写 47339520 B。1104 个收费叶与 F07-G 基准逐项一致，连同祖先共 1842 个节点的 3684 行指标变化。下表为两案共同的根逻辑已知小计，单位 B/步。

| 场景 | 读 | 写 |
|---|---:|---:|
| first | 137529010964 | 517464900 |
| baseline、rate | 137642257172 | 517464900 |
| history | 137755503480 | 517464904 |
| s5758 | 137688208148 | 517464900 |
| s5759 | 137688235796 | 517464900 |
| s5760 | 137688263544 | 517464904 |
| s5761 | 137688291192 | 517464904 |

基准驻留已知小计仍为 1560602590336 B。图结构与算术不变，保留 349 个 unsupported 和 partial/not_verified。总量仍为 null。I04 再计入 KDA、MLA 激活与两案门控差额。

每案 8 个场景分别从 I02 和 v6 重建预期，逐项核对独立场景、完整 JSON 和每路 787736 行 CSV。两案重复基准和 validate 往返一致。默认、C5、v2～v6 七组旧基准字节不变。F07-C 四场景和重复基准逐字节复现。未生成新 HTML，人工审阅留至 I05。

### 9.3 复现

正式目录为 `outputs/m2f07/integration/moe/verified/`。使用第 8.3 节的命令，保留 P，将 I 改为 `outputs/m2f07/integration/boundaries/verified`，D 改为 `outputs/m2f07/integration/moe/replay` 下的新目录，两处比对脚本均改为 `evals/m2/audit_f07_moe_integration.py`。没有 I02 历史导出时用 `--from-v6` 独立重建两批增量。

| 基准文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `774b2dedeeeea33d7d1f3a64afd27552811f924b2ede389df4cd34204826cd3d` |
| fused/baseline/kimi3_decode.nodes.csv | `f681d5500fd94409724ebdab67fd7dc06cf5138c85307fd541a809f8f9a407a4` |
| materialized/baseline/kimi3_decode.json | `44bf74d6f2839d07d593f1c253792085ebfcac78ebd82f6821d76de80ae2d6d7` |
| materialized/baseline/kimi3_decode.nodes.csv | `f13e353378502b1fb627c88db9ca1db9c2c7f00344b1468cc13a1684909512e5` |

## 10. I04 Attention 激活访问（2026-12-24）

仅显式 v7 启用 `m2-resource-17-activation-attention`。`attention_flow.py` 提供 F07-D/E 与产品共用的纯计算计划。`attention_boundaries.py` 根据快照分层和配置核对投影、形状、输入输出、存储别名及旧费用。叶增量与 I02、I03 的归属互斥，由原父链统一汇总。

### 10.1 接入与限制

- 69 层 KDA 每层 7 项归于 6 个叶。合并投影只读一次输入。保留卷积和门控 Norm 已计部分。gate_bias 和 beta_sigmoid 新增读 24576 和 192 B，写方向逐字段不变。beta_heads 是 beta_sigmoid 的视图，核对共享存储的成员身份。
- 每层 recurrence.cast_back 的旧依据保留在 assumptions 中。内核内部读 0 B，递推临时输出写 24576 B，随后 runtime.copy_to_core 读写各 24576 B。该叶扩展后的读写小计是 24576 / 49152 B，均为 incomplete。只有此处允许扩展原 known 0 的读。
- 24 层 NoPE MLA 按 Q/KV 与 gate 分投影，分别读 14336 B，分别写 4224 / 24576 B。旧吸收投影、KV、pv 及权重不重复计。融合案保留 output_sigmoid 原未知字段。单独物化案在该叶各增读写 24576 B，gate_mul 改读物化结果，字节数不变。
- 相对 I03，融合案新增读写 8736960 / 15498432 B，单独物化案新增 9326784 / 16088256 B。两案各自的累计范围见第 3、5 节。基准驻留小计同为 1560602590336 B。未把局部峰值加入驻留。完整流量、临时峰值与物理访问仍未知。保留 partial/not_verified、349 个 unsupported 和空运行时绑定。

### 10.2 数据核验

两案各 8 个场景分别从 I03 和 v6 重建，逐字段比较独立场景、完整 JSON 和每路每案 787736 行 CSV。融合案 1947 项归于 1878 个叶，单独物化案 1971 项归于 1902 个叶。对照 F07-G 时将选行及复制映射到第 3.2 节的实际归属。四个主场景分别核对 374 条交接和 186 个内部样本。四个额外场景以基准激活增量和各自 v6 旧值核对跨页边界。

每场景两案的数值差异只涉及 24 个 output_sigmoid、24 个 Attention、24 个层、Decode 和根的 148 行读写。第 5 节四组小计全部一致，跨页结果如下，单位 B/步。

| S | 融合读 | 融合写 | 单独物化读 | 单独物化写 |
|---|---:|---:|---:|---:|
| 5758 | 137696945108 | 532963332 | 137697534932 | 533553156 |
| 5759 | 137696972756 | 532963332 | 137697562580 | 533553156 |
| 5760 | 137697000504 | 532963336 | 137697590328 | 533553160 |
| 5761 | 137697028152 | 532963336 | 137697617976 | 533553160 |

### 10.3 复现

正式目录为 `outputs/m2f07/integration/attention/verified/`。复用第 8.3 节命令，保留 P，令 I 为 `outputs/m2f07/integration/moe/verified`，D 为 `outputs/m2f07/integration/attention/replay` 下的新目录。两处比对脚本均替换为 `evals/m2/audit_f07_attention_integration.py`。缺 I03 历史导出时可直接使用 `--from-v6`。生成后从仓库根目录核对历史独立清单与两案数值差异。

```bash
.venv/bin/python evals/m2/audit_f07_chain.py outputs/m2f07 --inputs "$P"
.venv/bin/python evals/m2/audit_f07_product_chain.py "$P" "$D" outputs/m2f07/chain/verified
```

| 基准文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `756e4a4cb4aa54c6c04bf2e0d0cce49ff23a251e044205ae1f4456ca8e8033ca` |
| fused/baseline/kimi3_decode.nodes.csv | `40ea25a561dfb67e2a09bdc47601c8b80c70a648440c61e885b998385df94822` |
| materialized/baseline/kimi3_decode.json | `89441cd33202630058fabebb61f0099f2bf6c4511096d94d77b291d6c37ad9cd` |
| materialized/baseline/kimi3_decode.nodes.csv | `0e0a6a41699df60547a6f53c5ecc52bff490fba9ff588148b6fde37ab72586c4` |

两案基准重复构建和 validate 往返字节一致。默认、C5、v2～v6 的独立场景和 JSON/CSV 保持原样。F07-D 的 kda/final 和 F07-E 的 mla/verified 分别复跑四场景及重复基准，逐字节一致。历史 I02、I03 的融合基准也通过各自比对脚本。

I05 再执行第 6 节离线报告验收。I04 不生成 HTML，不更新 previews，不沿用旧报告签核。F07、Q05、M2 仍开放。

## 11. I05 离线验收（2026-12-24）

**自动技术核验及融合基准人工审阅通过。** 目录为 `outputs/m2f07/integration/acceptance/`，汇总为 `acceptance.json`。公式版本沿用 I04。未更改产品指标、UI、布局、schema、CLI 或 previews。F07 在显式 v7 范围内关闭，Q05 和 M2 仍开放。

### 11.1 人工审阅入口

仅审阅 `fused/baseline/report.html`，S=4096、20 token/s。下载 HTML 后可单独离线打开。人工结论仅绑定下表第一行的 SHA-256。其余五份用于技术对照。

| 相对路径 | SHA-256 |
|---|---|
| fused/baseline/report.html | `116008dfdc024c2fe7e63c910f0b1b242cc4acb6fc16230d95e2f3dedfa405d6` |
| fused/rate/report.html | `949bceb3a6a5a7c2d034cc2438b4f6fe753034f98f562061ff9556f1359af503` |
| fused/history/report.html | `d2d0c4de5c10950126cab28bad5554ff30d28a5202f8a1c55cf6fcafa759f9f9` |
| materialized/baseline/report.html | `6d1036cea801e6631267f56c5c2aa6dc8e81c2408392b14bd8b5984e78b445b7` |
| materialized/rate/report.html | `16f47b502639443be4f04b87be2e16415a3ea0729bd72a9be7f6ee06ab1bf8da` |
| materialized/history/report.html | `7cc1e58f78ca5ec37d1ebfc0bba3b13f272bedf82282a72654f0489041ed8a5e` |

请检查层次、箭头、下钻与节点详情是否清晰。可用记录 ID 定位，表中以点开头的路径接在 `kimi3.decode.baseline.decode` 后面。数值均为条件化的单步逻辑访问，单位 B。

| 位置 | 核对重点 |
|---|---|
| 根与 Decode | 读写已知小计 137650994132 / 532963332，驻留小计 1560602590336。可见融合条件，完整访问、临时峰值与物理流量未知 |
| `.layer.000.attention.recurrence.cast_back` | 内核内部读 0 与复制分开说明。含复制的读写小计 24576 / 49152，状态 incomplete |
| `.layer.001.ffn.selected_experts.combine` | 读写增量 114688 / 7168，直接写目标，无额外 finalize 复制 |
| `.layer.003.attention.output_sigmoid`、`.layer.003.attention.gate_mul` | 前者读写仍未知，后者说明融合 sigmoid，读写增量 49152 / 24576 |
| `.layer.012.pre_ffn.cast_back`、`.output.final_norm.square` | 前缀替换无额外复制。最终选行与 Norm 输入读取分开，索引未计 |

### 11.2 技术核验

- 两案 first、baseline、rate、history 各自从 I03 与 v6 重建预期并对账。first 仅核对数据，98446 项指标。另三场景各导出独立报告，每份 98470 项指标、620 个数据块。逐字段验证原始数据与展示记录。两案各自重复基准的四个文件字节一致。
- Chromium 141.0.7390.37、Firefox 142.0.1 断网打开单文件，共 12 次加载及下载检查。JSON、CSV 与 I04 原件一致，HTML 下载与本次导出一致。无外部请求和控制台错误。索引损坏与缺少原生 API 均明确报错。
- 两案基准分别在两个浏览器执行 16 项通用交互和 72 项详情检查。保留历史 58 项，F07 新增 14 项，覆盖条件、AttnRes、选行、MoE、KDA、MLA 两种门控。另用 F06 基准执行双浏览器交互回归。截图仅用于定位，汇总保留 `visual_acceptance=requires_human_review`。

### 11.3 复现

B 指向隔离的 Playwright 1.56.0 Python 环境，按该环境设置 PLAYWRIGHT_BROWSERS_PATH。使用新目录，保留 I03、I04 和 v6 的独立历史输入。若无 I03 原件，仅可执行 v6 路径和离线检查，不能伪造双路径回执。

```bash
set -e
F=outputs/m2f07/integration
P=$F/attention/verified
V=outputs/m2f06/integration/consumer/verified
D=$F/acceptance-replay
B=.browser-venv/bin/python
mkdir "$D"
for mode in fused materialized; do
  A=$D/$mode
  mkdir "$A"
  for name in first baseline rate history repeat; do
    if [ "$name" != repeat ]; then
      .venv/bin/python evals/m2/audit_f07_attention_integration.py         "$F/moe/verified/$mode/$name" "$P/$mode/$name" "$mode" > "$A/audit-$name.json"
      .venv/bin/python evals/m2/audit_f07_attention_integration.py         "$V/$name" "$P/$mode/$name" "$mode" --from-v6 > "$A/v6-$name.json"
    fi
    if [ "$name" = first ]; then continue; fi
    .venv/bin/python scripts/export_m3.py "$P/$mode/$name/kimi3_decode.json" --output-dir "$A/$name"
    if [ "$name" = repeat ]; then continue; fi
    .venv/bin/python evals/m3/audit_delivery.py "$A/$name" --output "$A/delivery-$name.json"
    for b in chromium firefox; do
      "$B" evals/m3/browser_smoke.py "$A/$name" --browser "$b" --result-json "$A/smoke-$name-$b.json"
      if [ "$name" = baseline ]; then
        "$B" evals/m3/browser_interaction.py "$A/$name" --browser "$b"           --result-json "$A/interaction-$name-$b.json" --screenshots "$A/review-$b"
      fi
    done
  done
done
.venv/bin/python evals/m2/audit_f07_delivery.py "$D" --inputs "$P"
make preflight M0_REPORT_DIR="$D/preflight"
make verify-sources
```

### 11.4 人工审阅结论

2026-12-24 用户明确确认 F07-I05 人工审阅通过。结论仅绑定 `outputs/m2f07/integration/acceptance/fused/baseline/report.html`，SHA-256 为 `116008dfdc024c2fe7e63c910f0b1b242cc4acb6fc16230d95e2f3dedfa405d6`。其余五份保留自动核验结论。自动化回执保留生成时的审阅状态。

F07 在显式 v7 条件范围内关闭。完整逻辑访问量、全局临时峰值和物理流量仍未知，Q05 与 M2 仍开放。
