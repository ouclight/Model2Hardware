# M2-F05 · 权重运行格式与存储核对

2026-12-23。F04 的显式 v4 基准已获人工签核。F05-A 先独立核验专家权重，沿用固定 KIMI 3 文本 Decode 和 vLLM v0.34.0 的 Marlin W4A16 条件。结论只涉及参数本体载荷。现有产品公式、Artifact、UI、旧报告和预览保持不变。

## 1. 范围与次序

| 批次 | 范围 | 退出依据 |
| --- | --- | --- |
| A | 文本参数总清单、路由专家 MXFP4 及 Marlin 重排 | 每个文本条目唯一归属，校验 packed/scale、填充、融合、选中专家及字节守恒 |
| B | 普通投影、共享专家、Embedding、LM head、Norm、偏置等 | 逐类追溯构造 dtype、加载转换、窄化、融合、物化和别名。将已有 KDA 与 MLA 项逐笔对照 |
| C | 副本、生命周期和每步必要权重读取 | 区分加载中间量、常驻副本和逻辑访问。检查替换旧计划、父级去重和跨模块共享 |
| 后续产品接入 | 评审适用条件、配置兼容、版本与唯一归属后实施 | 独立对账与离线报告验收，未知项继续保留 |

A、B、C 的条件对账见下文。[F05-D 产品接入规格](M2_F05_INTEGRATION_SPEC.md) 五项决策已获用户确认，显式 v5 已接入 I02 普通参数容量、I03 专家容量及 I04 每步必要权重读取。I05 已完成双浏览器技术核验，基准 HTML 人工审阅通过。以下独立审计仍使用 v4。F05 在显式 v5 范围内关闭，Q02、Q05 和 M2 仍开放。

## 2. A 批输入和证据

使用模型提交 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。只读配置、索引、96 个权重头部、同版本实现以及公式为 `m2-resource-8-decode-output` 的显式 v4 Artifact。以 M0 清单、[F04 条件](M2_F04_INTEGRATION_SPEC.md)和 F02/F01 收据为基础。补充收据在 `evals/m2/{expert_layout,expert_padding,marlin_native}_sources.json`。不执行上游代码、不读权重载荷。

以下位置均相对固定 vLLM 仓库。第二至第五项的 Python 路径相对 `vllm/model_executor/layers/`。

1. `vllm/models/kimi_k3/nvidia/model.py` 386–436、550–578、1378–1468。普通非 MegaMoE 路径，专家采用 latent 宽 3584，TP=1 不触发最小分区扩展。w1、w3、w2 对应 gate、up、down。加载时可将 weight_packed 重新绑定至 weight，scale 后缀保留。
2. `fused_moe/activation.py` 35–54、`fused_moe/config.py` 1487–1493、`fused_moe/routed_experts.py` 190–204、580–614。SiTU 为门控激活，w13 有两片，w1 在前、w3 在后。w2 独立。按单分区、无偏置、无冗余专家、无预处理权重且加载成功分析。
3. `fused_moe/fused_moe_method_base.py` 72–102、`fused_moe/all2all_utils.py` 149–188、`quantization/mxfp4.py` 713–732、`fused_moe/oracle/mxfp4.py` 822–856。无 DeepEP 和 NIXL 时基类保持尺寸。CUDA Marlin 将隐藏宽度向 256 对齐、中间宽度向 128 对齐。3584 和 3072 均无需补齐。
4. `quantization/mxfp4.py` 734–841、923–958、1028–1053 和 `fused_moe/oracle/mxfp4.py` 1638–1652。初始 packed 和 scale 使用 U8，加载后调用 Marlin 重排并替换参数。替换本身不足以证明旧缓冲区已经释放。
5. `quantization/utils/marlin_utils_fp4.py` 125–131、262–285、498–580 和 `quantization/utils/marlin_utils.py` 509–537。逐专家以 INT32 视图转置并连续化，再进行重排。scale 从 E8M0 视图临时转换至参数类型，转置、置换并转回 float8_e8m0fnu。只计最终每元素 1 B。未验证数值逐位相等。
6. `csrc/quantization/marlin/marlin.cuh` 30–39 和 `gptq_marlin_repack.cu` 202–233。原生实现要求 K 为 16 的倍数、N 为 64 的倍数，4 位权重每 INT32 包含 8 个值。按实际输出分配公式推导形状。

## 3. 字节核对

文本 checkpoint 的 497052 个条目共 1559965606912 B，范围外另有 894717952 B。2598 个映射中 2596 个有逻辑权重节点，另两个是第 0 层无 Decode 消费者的 AttnRes 参数，共 28672 B。这两项保留在清单，不能据此认定没有驻留。专家匹配 92 × 896 × 3 × 2 = 494592 个条目。其余 2460 个文本条目的运行格式留给 B 批。

令 E 为单层专家数 896，N 为输出宽度，K 为归约宽度。packed 从 [E,N,K/2] U8 转为 [E,K/16,2N] INT32。scale 从 [E,N,K/32] U8 转为 [E,K/32,N] E8M0。独立从运行形状乘元素字节推导，再与各分片头部合计比较。同一份 w13 只收一次，加载前后不能直接相加。

| 每层参数 | 重排后形状 | 全部 896 个专家 B | 选中 16 个专家 B |
| --- | --- | ---: | ---: |
| w13_weight | [896,224,12288] | 9865003008 | 176160768 |
| w13_weight_scale | [896,112,6144] | 616562688 | 11010048 |
| w2_weight | [896,192,7168] | 4932501504 | 88080384 |
| w2_weight_scale | [896,96,3584] | 308281344 | 5505024 |
| 单层合计 | 四份参数 | 15722348544 | 280756224 |
| 92 层合计 | 368 份参数 | 1446456066048 | 25829572608 |

按每层 16 个互异有效 ID、每个选中矩阵及其 scale 各计一份，选中载荷为全量的 1/56。IR 中三条 gather 必须消费同层 topk 的 ID。仍保留格式节点的 unsupported，未证明实际访存次数、重载、缓存命中或 HBM 流量。全模型运行时容量、权重逻辑读取和加载峰值保留 null。不得将本表直接叠加到产品指标。

## 4. 复现

按[开发说明](DEVELOPMENT.md#f04-i04-显式输出链计费)生成 v4 基准，或使用已签核报告对应的 analysis.json。独立审计输出与历史目录分开。使用下列命令复跑。

```bash
.venv/bin/python -m model2hardware.linear_path_sources --expert-layout
A=outputs/m2f04/integration/acceptance/baseline/analysis.json
D=outputs/m2f05/layout/replay
.venv/bin/python scripts/audit_kimi3_expert_layout.py "$A" --output "$D/layout.json" --csv "$D/banks.csv"
.venv/bin/python -m pytest -q tests/test_expert_layout.py tests/test_source_bundle.py
```

正式目录为 `outputs/m2f05/layout/aligned/final/`。JSON 包含输入公式、配置和证据摘要、逐项清单、分类小计、条件及未知项。CSV 每层四行，记录来源模板、加载和运行形状、类型、全量及选中载荷。早期试跑目录不作验收依据。

### 复核结果

基准输入为 F04-I05 的 baseline/analysis.json，SHA-256 为 `80cd71887b62fb2e4c9d7145d178365140c2d6cb5a2cb9be02b4b7cd83061a2d`。3012 行清单覆盖全部文本条目。专家 packed 共 1361370415104 B，scale 共 85085650944 B。368 行 CSV 与 JSON 对应记录一致。重复生成两个文件逐字节相同。将 S 从 4096 改为 8192 后仅 JSON 的 history_tokens 变化，CSV 保持相同。

| 基准文件 | SHA-256 |
| --- | --- |
| layout.json | `e42f50cf54603f3e60f7f6dcde1306c395c90ca769f180825d49fa56f5f93739` |
| banks.csv | `52d5225944298adfec90fa6cacddae2ac6cdba5d29a533c53bfbf94234c78857` |

## 5. F05-B 其余文本基础参数

### 复现与适用范围

沿用 A 批 v4 基准与全部来源。脚本重新校验配置、权重头部、IR 绑定和专家边界。额外收据为 `evals/m2/ordinary_layout_sources.json`。下列命令写入新的复跑目录。

```bash
.venv/bin/python -m model2hardware.linear_path_sources --ordinary-layout
D=outputs/m2f05/ordinary/replay
.venv/bin/python scripts/audit_kimi3_ordinary_layout.py \
  outputs/m2f04/integration/acceptance/baseline/analysis.json \
  --output "$D/layout.json" --csv "$D/parameters.csv"
```

假定 TP=PP=1、普通 BF16 默认构造、无额外量化、参数替换或类型覆盖，且冷加载成功。范围包括共享专家和路由器，排除 A 批的路由专家 bank。每行按构造后的基础参数记录。`parameter` 是对账标识，`sources` 是原始权重名，`row_offsets` 是各来源在目标第 0 维的起点。合并参数的多个逻辑 tensor 可以指向同一行。没有实测分配、峰值和带宽结论。

### 固定实现依据

以下路径相对固定 vLLM 仓库的 `vllm/`。K3 文件位于 `models/kimi_k3/nvidia/`，层实现位于 `model_executor/layers/`。

| 类别 | 构造与加载证据 | 对账规则 |
| --- | --- | --- |
| 默认类型 | `model_executor/model_loader/base_loader.py` 86，`weight_utils.py` 1588～1603，`model_executor/utils.py` 79～101，`linear.py` 288，`layernorm.py` 63 | 先核对目标参数类型，再核对复制转换。普通参数按 BF16，显式 FP32 单列 |
| 词表 | K3 `model.py` 1012～1016、1519～1528，`vocab_parallel_embedding.py` 39、54～62、291～294、343～344、523～525 | 163840 行已按 64 对齐，未绑权。Embedding 与 LM head 各 2348810240 B |
| Dense、共享与路由 | K3 `model.py` 244～255、440～480、1336～1370，`fused_moe/router/gate_linear.py` 66～110、164～188、416～438 | gate、up 按行合并，首层各 33792 行，92 层共享专家各 6144 行。路由 logits 为 FP32，矩阵为 BF16，校正偏置为 FP32 |
| AttnRes | K3 `model.py` 824～844 | 首层入口无历史块，仍构造 norm、proj 两份参数，共 28672 B，保留空消费者 |
| KDA | K3 `kda.py` 93～112、641～692、808～824、879～897，`third_party/flash_linear_attention/ops/kda.py` 457～479 | Q、K、V、G、f_a、b 共 49376 行，无额外填充。QKV 卷积合并为 [36864,1,4]。卷积、dt_bias 和窄化的 A_log 为 FP32，门控 Norm 目标为 BF16 |
| MLA | K3 `mla.py` 220～255、290～296、565～567，`linear.py` 1595～1656 | q_a、kv_a、g 分别为 1536、576、12288 行。每层 kv_b 仅一份 [24576,512]，w_uk 和 w_uv 共享底层存储 |

### 对账与边界

2460 个文件条目覆盖 2320 个逻辑权重 tensor 及两份无消费者参数，合并为 1836 份基础参数。文件合计 113509540864 B。69 个 KDA 层各有两处差额，A_log 从 128 项截取 96 项，减少 128 B，门控 Norm 的 128 项从 FP32 转为 BF16，减少 256 B。合计减少 26496 B，条件基础载荷为 **113509514368 B**。

v4 已计 323 份权重的容量和每步读取各 648425344 B，独立算式为 `69 × (589824 + 49152 + 384) + 92 × 3584 + 24 × 25165824`。核验了 138 个条件为零的 KDA 额外副本。MLA 每层两个视图读取均为零，两个消费算子各读半份权重，另有 24576 和 98304 B 激活。LM head 已知读取小计 14336 B 全属输入激活。dt_bias 只核对已知小计，保留不完整状态。

`v4_read_credit_bytes=0` 表示本批未找到可抵扣的旧权重读，不能推导实际读为零。条件基础载荷与既有容量的差额 112861089024 B 不直接回填产品。K3 `low_latency_gemm.py` 1042～1089 的实现替换条件仍需结合生命周期检查。完整运行容量、每步权重读取与加载峰值均保留 null。F05-C 继续区分临时量、额外常驻副本、视图和每步访问归属。

### 复核结果

正式目录为 `outputs/m2f05/ordinary/final/`。基准 JSON 和 CSV 重复生成逐字节一致。1836 行 CSV 与 JSON 逐字段一致。来源、逻辑权重、347 个已计读取节点分别无重复。历史长度从 4096 变为 8192 时，CSV 字节相同，JSON 仅 `provenance.history_tokens` 变化。

| 基准文件 | SHA-256 |
| --- | --- |
| layout.json | `96bf0f01219caa4bd44106b029c91dd23a0480c7c86dd73795d23332313c5469` |
| parameters.csv | `b71f34e72f269f831f2b11433a6f43b7691988da7ab066b318854d8782bbd036` |

## 6. F05-C 权重生命周期与每步必要读取

### 复现

```bash
D=outputs/m2f05/lifecycle/replay
.venv/bin/python scripts/audit_kimi3_weight_lifecycle.py \
  outputs/m2f04/integration/acceptance/baseline/analysis.json \
  --output "$D/layout.json" --csv "$D/parameters.csv"
```

脚本从同一个 v4 Artifact 重建 A、B 两批证据，另核对 F03-A 与 F04 输出链收据。限定单请求、B=1、一步一个有效 token、完整词表投影、每层 16 个互异有效专家。沿用前两批的冷加载、普通 BF16、未分片、CUDA Marlin 条件，排除预加工、直接重载、DCP、外部保留转换副本等情况。只分析静态源码，不执行 GPU kernel。

### 生命周期与副本

固定 vLLM 的下列路径相对 `vllm/model_executor/`，K3 路径相对 `vllm/models/kimi_k3/nvidia/`。

1. `layers/quantization/mxfp4.py` 923～958 先完成四个参数的转换再逐个替换。`layers/fused_moe/oracle/mxfp4.py` 1638～1652 和 `layers/quantization/utils/marlin_utils_fp4.py` 262～285、498～580 分别构造 packed 输出与拼接后的 scale。转换返回、首次替换之前，单层原始四份参数与四份输出各 15722348544 B，同时存在的参数载荷共 31444697088 B。逐专家连续化、scale 转型和拼接中间量可能另占空间。92 个层的这个瞬间不能累加为加载峰值。
2. `utils.py` 106～163、165～260 的 `replace_parameter` 在已有普通 Parameter、非 meta、无在线替换、同设备、独立且稠密的源与目标、偏移对齐、字节相等时通过 `_in_own_storage` 写回。转换局部引用已释放且无外部持有时，重排额外常驻副本为 0 B。保留基础参数一次。分配器缓存、实际释放时点、全部后端额外副本及工作区未证实。
3. K3 `mla.py` 444～482 与 `layers/attention/mla_attention.py` 416～434 结合 F03 的同类型未量化条件，按同一 kv_b 的两个视图处理，排除 DCP 收集分支。K3 `kda.py` 554～569、879～897 的两个条件副本沿用 v4 已核对的 138 个零容量 storage。K3 `low_latency_gemm.py` 1008～1090 对方法的替换本身不另收完整矩阵。其他实现内部重排保留未知。
4. `layers/vocab_parallel_embedding.py` 90～91 取单行，LM head 沿用 F04 完整投影。`layers/fused_moe/experts/marlin_moe.py` 823～830 传递两组矩阵、scale 和 top-k ID。每层只按选中专家计算必要权重。逻辑 gate 与 up 各分摊 w13 的一半，down 使用 w2。该分摊不要求重排后连续分片，也不推断 gather 实际物化。

### 归属与去重

CSV 的 `parameter` 标识一份基础参数，`read_by_owner` 将必要字节分配到逻辑消费叶，`nodes` 沿真实父链汇总。容量取子树所引用的完整参数 ID 并集，读取取各不重叠逻辑份额之和。例如 gate 和 up 各引用整个 w13 的 packed 及 scale，父级只计一份，两者读取各占所选部分的一半。普通融合投影按 B 批行偏移拆分读取。MLA 使用 q_absorb、v_expand 已计权重，跳过视图自身及激活。首层两份无消费者参数只挂在第 0 层及其祖先，读取为零。

`required_read_bytes` 以一次 Decode 中每个必要参数片段读取一次为条件，排除重复加载、激活、索引、临时物化和 HBM 推断。`uncredited_*` 仅为与旧产品权重计划的差额。产品接入应保留已有权重份额和独立的激活小计，替换重叠的旧计划，逐叶重算汇总。禁止将全表直接加在旧根节点上。

| 项目 | 条件基础参数 B | 一步必要权重读取 B |
| --- | ---: | ---: |
| 路由专家 packed 与 scale | 1446456066048 | 25829572608 |
| 其余文本参数 | 113509514368 | 111160689792 |
| 合计 | 1559965580416 | 136990262400 |
| v4 已计份额 | 648425344 | 648425344 |
| 未计差额 | 1559317155072 | 136341837056 |

独立验算时，路由专家读取为全量乘 16/896，其余参数读取为基础载荷减 `(163840 - 1) × 7168 × 2` 和首层无消费者的 28672 B。完整逻辑读取、运行总容量、其余常驻副本与加载峰值继续为 null。F05-C 不改变产品公式、已审阅报告、图形或覆盖状态。

### 复核结果

正式目录为 `outputs/m2f05/lifecycle/final/`。2204 行参数 CSV 与 JSON 逐字段一致，2620 个逻辑消费节点的读取按明细复算一致，共 4087 个有权重归属的节点。逐层验证 92 个 selected_experts 模块各有 4 份基础参数、15722348544 B 容量和 280756224 B 必要读取。重复基准 JSON 和 CSV 字节一致。单独将 S 从 4096 增到 8192 或将速度目标从 20 增到 40 Token/s，CSV 保持一致，JSON 仅对应场景字段变化。

| 基准文件 | SHA-256 |
| --- | --- |
| layout.json | `10c45684a5f8dda45cb77aff7636b4b45c2c96a60c14ee0af961fce2b71b5feb` |
| parameters.csv | `7c411c64174196e6bc3214e87d51815612169668e7c2c692b3dad1dbd3d4ed71` |

F05-D 已确定显式条件、旧版本兼容、融合存储的归属和读取替换规则。尤其要处理单个逻辑 bank 引用 packed 与 scale 两个参数、多个逻辑叶共享一个融合参数以及无消费参数的模块级归属。
