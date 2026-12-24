# M2 F07 激活、工作区与访问计划

## 1. F07-A 独立盘点（2026-12-24）

本批回答两个问题。现有 v6 在哪些算子上仍缺读写证据？按给定顺序和已知别名关系，如何核算同时存活的对象？开发审计独立输出 JSON 和 CSV，不改变产品、默认计划、v6 数值、UI 或历史报告。F07、Q05 和 M2 仍开放。

只接受 [F06-I04 第 10 节](M2_F06_INTEGRATION_SPEC.md) 的四个原始导出。入口按文件 SHA-256 白名单、场景、显式 v6 配置、快照和公式 `m2-resource-14-addressing-consumer` 校验。重排 JSON 也会被拒绝。模型固定为 KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，运行时固定为 vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。来源复用 `evals/m2/mla_sources.json` 和 `mla_memory_sources.json`。首 token 是 S=0 边界用例，不据此推断服务实际调度。

## 2. 逻辑引用与访问缺口

按 IR 中 operator 的登记顺序从 0 编号，要求每个算子恰有一个输出，消费者排在生产者之后。激活区间为 `[生产步, 最后消费步 + 1)`，无消费者的终端输出保留至图末。生产与末次读取同一步时两者都计入。各 storage ID 按活跃引用数的零与非零转换去重，间断区间不填平。最高 ID 数的首次位置与最高字节数分别计算，任何参与容量未知时，字节峰值返回 null。

四个场景各有 16,195 个算子，其中 349 个仍为 unsupported。输出中有 48 个权重视图和 162 个持久状态，均排除在激活区间外。15,985 个激活张量对应 15,175 个 storage ID，分别有 14,434、672、69 个 ID 被引用一次、两次、三次。14,853 个激活存储类型未知，全部激活的实际存储形状与容量未知。IR 未登记独立 workspace 记录，不能按零占用处理。

四个场景首次达到 **18 个同时活跃的激活 ID** 的位置均为第 14,858 步（从 0 起），节点 `kimi3.decode.baseline.decode.layer.085.attention.recurrence.state_decay`。真实执行顺序、融合物化、别名、异步释放及复用仍待核验。此计数不能用于估算设备内存峰值。

| 算子级指标 | known | incomplete | unknown |
|---|---:|---:|---:|
| logical_read | 4,898 | 2,368 | 8,929 |
| logical_write | 4,993 | 71 | 11,131 |

CSV 的 bytes 和 subtotal 分列保存原值与已知小计，空白对应 null。状态覆盖整个算子，可能包括权重、状态或条件零。不能从 known 数推断激活覆盖率。激活总读、总写、全模型临时峰值继续为 null。

## 3. 单次 Triton MLA 三缓冲区样例

复用 [F03 第 6 节](M2_F03_MLA_SPEC.md) 的静态证据。固定源码根目录为上述运行时快照的 `vllm/`。

- `v1/attention/backends/mla/triton_mla.py` 第 41–83、289–378 行给出切分、输出和 LSE 初始化、logits 请求。
- `v1/worker/workspace.py` 第 190–222 行给出共享工作区对齐。未初始化管理器时另走分配路径。
- `v1/attention/ops/triton_decode_attention.py` 第 366–479、619–658 行给出分阶段写入、读取和输出。中间流量按非空分片计。

仅作 selected=false 条件算例。单行、BF16、无滑窗、非 batch-invariant，令元数据最大长度 M 等于可见长度 N=S+1。分片数 K 取 max(1, floor(M/512)) 向上取到 2 的幂，再限制在 2 × SM 数以内。表中假设 SM 足够，上限不截断。输出 96 × 512 × 2 B，LSE 96 × 2 B，logits 为 96 × 513 × 4 × K B。按输出初始化、LSE 初始化、请求临时空间、第一阶段、第二阶段、返回编号 0–5，三个区间依次为 [0,6)、[1,6)、[2,5)。仅考察调用内使用窗口，返回后不推断释放。

| 场景 | S | 单请求 Token/s | K | logits 有效 B | 管理器对齐请求 B | 三者同时有效 B |
|---|---:|---:|---:|---:|---:|---:|
| first | 0 | 20 | 1 | 196,992 | 197,120 | 295,488 |
| baseline | 4,096 | 20 | 8 | 1,575,936 | 1,575,936 | 1,674,432 |
| rate | 4,096 | 40 | 8 | 1,575,936 | 1,575,936 | 1,674,432 |
| history | 8,192 | 20 | 16 | 3,151,872 | 3,151,872 | 3,250,368 |

管理器按 256 B 对齐。实际预留量未知。输出及 LSE 的 98,496 B 结果写已在 24 个 MLA 层的各自 pv 叶计入，不能再次收费。初始化有效载荷另列，实际初始化流量待核验。单次样例不乘层数、不叠加到 v6，不用于推断 HBM 流量、设备峰值或时延。

## 4. 复现和独立核验

在仓库根目录使用已恢复的来源及 F06-I04 导出。复跑可更换 D 为新目录。

```bash
set -e
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/inventory/verified
for scene in first baseline rate history repeat; do
  mkdir -p "$D/$scene"
  .venv/bin/python scripts/audit_kimi3_liveness.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene/inventory.json" --csv "$D/$scene/operators.csv"
done
.venv/bin/python evals/m2/audit_f07_liveness.py "$D" --inputs "$P"
sha256sum "$D/baseline/"*
```

独立脚本仅用标准库，从原始 JSON 逐步建立存活集合，核对四场景共 64,780 行 JSON/CSV、模块汇总、来源收据、三缓冲区与已有 pv 计费。重复基准两文件字节一致，rate 与 baseline 的算子 CSV 一致。单测另枚举 1,000 组区间，含重叠别名与相邻区间。

| baseline 文件 | SHA-256 |
|---|---|
| inventory.json | `66e4cde2ebb3f5d4c26dfc6f97666fe6bfe1c80dfb6c366d6808f99ac3d6ab75` |
| operators.csv | `8a318bd809b18461eeb06c3ce41989da7f0f58085d25e16bc51f01ee5e6592ad` |

## 5. F07-A 后续范围（历史）

F07-B 优先追踪 AttnRes。pre_attention 与 pre_ffn 共 5,004 个算子全部写未知，读未知 4,448 个、读不完整 556 个。沿 C9 和 F01 条件链核验跨层残差、前缀替换、块写回和最终出口，区分视图、复制、类型转换与内部临时量，明确读写归属及旧计划替换规则。NoOP 不推出零复制。其后继续 MoE（4,600 个写未知）、其他模块和跨区域复用，产品接入另行评审。

## 6. F07-B AttnRes 跨层激活与访问归属（2026-12-24）

本批在第 1 节的固定输入上输出独立条件账目。沿用 C9 的 ordinary forward 调用顺序、F01 的 eager Marlin BF16 条件和 v6 的融合边界政策。限定单请求单行、PP=1、无 SP、无辅助采集、无专用 Decode，假设布局、设备、对齐和相应实现入口有效且调用成功。未指定实际 AttnRes 后端，报告保持 `selected=false`。本批不回填产品，不将数学算子删除或重写为零访问。

### 6.1 源码与执行路径

沿用固定 M0 清单及 `evals/m2/activation_sources.json`，报告记录四份源码的 SHA-256 和行区间。

| vLLM 文件 | 复核内容 |
|---|---|
| `vllm/models/kimi_k3/nvidia/model.py` | 822–829、874–888、902–921 确定块号及前后两个调用。1241–1265 分配整块缓冲区、令 prefix 引用 embedding。1292–1305 消费末层 FFN 输出 |
| `vllm/models/kimi_k3/nvidia/ops/attn_res.py` | 67–94 在有 delta 时更新原 prefix，再按条件写块。99–135 读取历史块和 prefix。157–166 写结果。182–244 分派 native 或分配 Triton 输出 |
| `vllm/_custom_ops.py` | 2949–2975 为 native 分配独立输出 |
| `csrc/kimi_k3/attn_res_kernel.cu` | 39–47、378–409 选择块、prefix 和 delta。456–474、499–516 分支分别更新原位 prefix 和新块。761–879 写结果。968–1027 分派 |

以 0 为层号起点，层 i 的 pre_attention、pre_ffn 调用号为 2i、2i+1。调用 186 是 final_attnres。以下规则覆盖 5,004 个层内 AttnRes 叶、20 个最终叶、93 个 attention_prefix、93 个 residual 和 8 个 block_write，合计 5,218 个叶，每个只归属一个调用。

1. 首次调用直接读取 embedding，不带 delta。后续 pre_attention 在调用内加上前一层 FFN 输出，原位更新 prefix。IR 的前层 residual.add 归属本次调用。第 92 层的 residual.add 由最终调用消费。
2. 第 0、12、24、36、48、60、72、84 层先使用旧块数，在 pre_attention 将当前更新后的 prefix 写入新槽。槽中保存归一化前的值。pre_ffn 才把新槽纳入读取。例为第 12 层，调用 24 读取槽 0、合入第 11 层 FFN 输出并写槽 1，调用 25 读取槽 0、1。
3. 这八层的 pre_ffn 直接把 prefix 改指向 attention.o_proj，不传 delta，不产生独立 reset 复制。其他 85 层合入本层 Attention 输出并原位写回。该结论只依赖这里的引用赋值，不推广到一般 identity 或 NoOP。
4. 每次调用把激活边界账目归到本次 cast_back，含内部更新、读块和保存块。stack、FP32 转换、softmax 和归一化属于融合计算，未看到独立外部张量分配。Triton 重新加载 prefix 属于内部访问，按边界政策不重复累计。寄存器、共享内存和溢出未知。
5. 结果独立写出。最终结果的消费者 `output.final_norm.square` 已在 v6 有 14,336 B 读取小计，该读取留在原消费者。调用内既有 558 个权重读取叶共 7,999,488 B，保留原归属，不计入新增激活。
6. 首层 pre_attention 无历史块。Triton 直接使用 prefix，native 源码第 327–361 行含打分权重预加载，第 991–994 行对零块分派单来源模板。v6 没有这里的两个打分权重读取叶。编译后是否实际加载未核验，不能据源码语句追加流量，也不宣称所有后端均跳过权重访问。

### 6.2 条件数值与存活区间

令 V = 7,168 × 2 = 14,336 B。对已有 b 个块、delta 标志 d 和保存标志 w 的一次调用，激活读为 (1+b+d) × V，写为 (1+d+w) × V。两标志按 0 或 1 取值。共 187 次调用，历史块读取次数合计 816，有 delta 的调用 178 次，写块 8 次。

| 单请求单步 Decode | 读 B | 写 B |
|---|---:|---:|
| prefix | 2,680,832 | 2,551,808 |
| delta | 2,551,808 | 0 |
| 历史块 | 11,698,176 | 114,688 |
| 本次调用输出 | 0 | 2,680,832 |
| 激活边界合计 | **16,930,816** | **5,347,328** |

表中零仅表示该方向不属于该调用边界。上游生产 delta 和下游读取结果仍由相应模块负责。四个场景的调用账目相同。S 和目标速率未改变这一固定单行的数据形状。

`usage` 以 AttnRes 调用号表示半开区间。embedding 作为 prefix 使用于 [0,1)，随后 8 个 Attention 输出按顺序接替，最后一段为 [169,187)。各槽 j 的有效内容区间为 [24j,187)。8 个槽是同一块 [1,8,7168] 缓冲区中的切片，整块有效载荷 114,688 B，只算一份容量。上述区间不覆盖调用间其他算子对张量的占用，不能作为分配器生命周期。物理流量、全局临时峰值保留 null。

### 6.3 复现与独立核验

先完成第 4 节的清单核验，再执行以下命令。

```bash
set -e
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/attnres/final
mkdir -p "$D"
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_attnres_access.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene.json"
done
.venv/bin/python evals/m2/audit_f07_attnres.py "$D" --inventory outputs/m2f07/inventory/verified
sha256sum "$D/baseline.json"
```

标准库复核脚本从 F07-A 的叶记录反向推导负责调用，逐项检查 4 × 5,218 个归属、别名、区间、已有计费和汇总。baseline 与 repeat 字节一致，baseline SHA-256 为 `a2ccd633359b70beb37eded3e300a4d30aea6acab3a915379e37d7044fee7ab9`。共享输入校验逻辑后，F07-A 基准 JSON/CSV 重导出也与原件一致。

### 6.4 下一步

建议 F07-C 从 MoE 的 92 层开始，先核验共享分支、latent 降维和升维、归约与最终合并的实际输出缓冲区。区分普通 forward、原位累加、额外转换和 NoOP 路径，核对已计路由读写及权重，避免把专家工作区按 92 层累加。产品接入另行评审。F07、Q05 和 M2 继续开放。

## 7. F07-C MoE 激活、归约与工作区（2026-12-24）

### 7.1 审计范围

沿用第 1 节固定输入和 F01、F04、F05 的静态证据。第 1–92 层各有 59 个 MoE 算子，共 5,428 个，保留 276 个 unsupported。第 0 层的 dense MLP 另计。本批逐层核对原始 IR 与旧计划，并由 F07-B 独立验证输入来自本层 pre_ffn.cast_back，输出交给下一层 pre_attention，最后一层交给 final_attnres。

只讨论单行有效 Decode、无分片、普通 eager CUDA、BF16、Marlin W4A16 Standard、同步 NoDPEP、无 LoRA、无额外 hook、无额外类型转换或隐藏维填充的成功调用。指定融合 SiTU 与 vllm_c RMSNorm 作条件算例。未选择实际执行环境，两个案例均为 selected=false。所有结果独立于 v6 产品数据。

以下路径在固定运行时快照中，报告保存 11 份文件的行号和哈希。表中 F 表示 `vllm/model_executor/layers/fused_moe/`。

| 源码 | 关键证据 |
|---|---|
| `vllm/models/kimi_k3/nvidia/model.py` 291–305、319–343、452–518、550–578、615–688 | 共享专家使用原输入，路由分支先降维。普通路径把共享输入传给 runner。MegaMoE 才显式传共享输出作 residual |
| F 下 `runner/moe_runner.py` 396–428、773–813 | 先处理 routed 归约，再变换输出，最后 shared_output + fused_output。比例为 1，无额外缩放。普通路径不套用 addmm_ 或 add_ |
| `vllm/model_executor/layers/activation.py` 184–202、F 下 `activation.py` 361–379、`vllm/kernels/vllm_c.py` 15–44 | 条件分支输出同型缓冲区。共享与路由 SiTU 各融合计算，逻辑 FP32 中间量不单独收取外部流量 |
| F 下 `experts/marlin_moe.py` 90–194、286–363、599–668、690–739、849–858 | gate/up 合并输出，第二次 GEMM 带权，按 16 个槽归约。两个工作区交换传入 |
| F 下 `modular_kernel.py` 247–259、924–931、1207–1281、1414–1474、1506–1517、1596–1663 | 保留两块工作区和独立输出。满足别名条件时改用调用方目标 |
| F 下 `prepare_finalize/no_dp_ep.py` 41–104、`topk_weight_and_reduce.py` 43–74、`utils.py` 302–309 | 已归约的输出仍需判断对象身份。同对象返回，不同对象且形状匹配时复制。连续缓存缩小采用切片视图 |
| `vllm/model_executor/layers/quantization/utils/marlin_utils.py` 30、399–437 | 中间宽度、Marlin 锁的形状与有序复用条件 |

### 7.2 每层访问归属

每个外部边界按有效元素计一次。以下为调用内数据依赖，表的行序不约束不同流的先后。每个 owner 都相对本层 ffn 路径，表示开发账目的归属建议。两个 gate_proj 分别承担本分支 gate/up 合并后的激活访问，各自的 up_proj 权重仍由原计划计入。

| owner | 读 B | 写 B | 有效数据 |
|---|---:|---:|---|
| router.projection | 14,336 | 3,584 | 原输入到 896 个 FP32 logits |
| routed_down_proj | 14,336 | 7,168 | 7,168 维降至 3,584 维 |
| selected_experts.gate_proj | 7,168 | 196,608 | 读取一行 latent，生成 16 × 6,144。按唯一输入计，未假设复制 16 份 |
| selected_experts.situ.cast_back | 196,608 | 98,304 | 16 × 3,072 |
| selected_experts.down_proj | 98,304 | 114,688 | 16 × 3,584，融合加权 |
| selected_experts.combine | 114,688 | 7,168 | 归约为单行，另有 topk 控制依赖 |
| routed_norm.affine | 7,168 | 7,168 | 同型 RMSNorm |
| routed_up_proj | 7,168 | 14,336 | 恢复至 7,168 维 |
| shared.gate_proj | 14,336 | 24,576 | 两个共享专家合并宽度 6,144，再拼接 gate/up |
| shared.situ.cast_back | 24,576 | 12,288 | 共享激活 |
| shared.down_proj | 12,288 | 14,336 | 共享输出 |
| merge | 28,672 | 14,336 | 两个输入与独立结果共 43,008 B 同时有效 |

归约的调用方目标来自 hidden_states.new_empty。CUDA 下，无专用目标、形状类型设备匹配且目标连续时，归约直接写入该对象，NoOP 身份检查成立。另列同形但对象不同且允许复制的对照，在 combine 增加一次 finalize_copy，读写各 7,168 B。该对照不表示已观察到此次复制，也不与直接路径相加。

| 条件 | 每层读 B | 每层写 B | 92 层读 B/token | 92 层写 B/token |
|---|---:|---:|---:|---:|
| 直接写入目标 | 539,648 | 514,560 | 49,647,616 | 47,339,520 |
| 每层均需复制 | 546,816 | 521,728 | 50,307,072 | 47,998,976 |

单独保留 v6 原有权重读取 60,776,124,416 B、路由读取 659,456 B 和写入 11,776 B。路由读取含 logits 与校正偏置，写入含 ID 和概率。上述激活账目只计 logits 的生产，未把路由已有的消费再算一次。F07-B 已覆盖 merge 的后续消费。ID 和概率在专家内的具体访问、排序、对齐、内部重复加载、其他量化实现和 kernel 内临时量仍未闭合。不能将表中小计写为完整 MoE 流量或物理访存。

### 7.3 工作区与存活关系

令 M=1、T=16、N=3,072、K=3,584，BF16 每元素 2 B。取单 chunk。局部步骤 0–4 依次为合并 gate/up、SiTU、带权 down、归约和可选复制。以下为半开使用区间。

| 缓冲区 | 有效申请 B | 使用关系 |
|---|---:|---|
| workspace2 | 2 × M × T × max(2N,K) = 196,608 | [0,2) 存 gate/up，[2,4) 复用前 114,688 B 存带权 down |
| workspace13 | 2 × M × T × max(N,K) = 114,688 | [1,3) 存 98,304 B SiTU 结果。仅复制对照在 [3,5) 复用前 7,168 B 暂存归约结果 |
| 单独输出 | 2 × M × K = 7,168 | 两条路径均保留。直接路径在归约时写入，对照在复制时写入 |

单次两块工作区同时申请 311,296 B（304 KiB），不叠加视图字节或乘以 92。另有按 stream、ubatch、lane 区分的锁，每 SM 4 个 INT32 即 16 B，未指定实际 SM 数量及并行实例数。工作区管理器实际预留、异步重叠和全局临时峰值保持未知。共享合并的三个向量与专家工作区没有已证实的共同峰值时点。

### 7.4 复现与验收

先完成第 4 节和第 6.3 节。共用的层内计划由每层相对路径关联，`operations` 中的 inputs、output 和 `workspace_uses` 可用于核查缓冲区复用。

```bash
set -e
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/moe/final
mkdir -p "$D"
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_moe_activation.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene.json"
done
.venv/bin/python evals/m2/audit_f07_moe.py "$D" \
  --inventory outputs/m2f07/inventory/verified --attnres outputs/m2f07/attnres/final
sha256sum "$D/baseline.json"
```

四场景分别与 F07-A、F07-B 对账，逐层验证旧计费、两个分支和跨层衔接。重复基准字节一致，baseline SHA-256 为 `8cf604a565a32b834470799aac145eaf427261b28f6e3d5a38c21b1f7a4b1278`。独立核验拒绝了篡改工作区、末层去向、别名标志、复制写入、使用区间、原权重、合并输入或未知峰值的 8 个样例。

建议 F07-D 优先核验 KDA 的投影、拼接、转换与输出边界，检查既有卷积、递推和门控归一化读写归属。随后处理 MLA、dense、Embedding 等剩余边界和跨模块存活。产品接入另行评审。F07、Q05、M2 仍开放。

## 8. F07-D KDA 激活、复制与访问归属（2026-12-24）

### 8.1 固定路径

沿用第 1 节四份固定 v6 输入、F01 类型链、F02 的卷积与 F04 的门控归一化条件。分析 69 层 KDA，每层 64 个逻辑算子。限定单请求、单个有效 token、有效正状态槽、普通 eager BF16、非投机、无 Prefill、无图捕获重叠投影、Triton 递推、连续 core 和原位 FLA 门控 RMSNorm。假设所需元数据存在、普通线性投影输出连续且无额外精度覆盖。S=0 仅用作纯 Decode 边界样例。调度器可能把没有历史状态的请求归入 Prefill，不从本例推断实际调度。

静态核验复用 M0 清单和 `evals/m2/gated_norm_sources.json`。五份固定实现的 SHA-256 与行号随 JSON 导出。下表中的 K 为 `vllm/models/kimi_k3/nvidia/`。

| 源码 | 执行条件与结果 |
|---|---|
| K 下 `kda.py` 616–678、930–992 | 合并投影、切片、f_b 投影、分配 core、展平和输出投影。普通路径不走捕获时的重叠投影 |
| K 下 `kda_metadata.py` 330–358、445–458、627–635 | non_spec_token_start 初始为 None，混合投机分支才可设置连续子区间 |
| K 下 `kda.py` 1110–1129、1163–1172、1221–1249、1310–1317、1501–1554 | 普通路径取有效行，不执行投机重排。non_spec_out 为 None，卷积单独分配输出，递推结果切片写回 core，再调用门控 Norm |
| `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` 1167–1196、1218–1236、1282–1295 | 检查末维连续和输出条件。输入转状态类型，返回值转原输入类型，两者在本例都是 BF16 |
| K 下 `ops/third_party/kda/fused_recurrent.py` 524–580、582–671 | 读取有效行的 Q/K/V、raw_g 和 raw_beta。未传目标时独立分配与 packed QKV 同型的 out，另行原位更新状态 |
| `vllm/third_party/flash_linear_attention/ops/kda.py` 337–374、417–449、510–527 | 连续 x 经 reshape 复用原存储，D=128 时 gate 使用行步长。无 out_dtype 覆盖时 y=x，rstd 按头分配 |

### 8.2 合并投影与边界

输入为 pre_attention.cast_back 的 7,168 个 BF16 元素。普通合并投影一次读取 14,336 B，输出 49,376 个 BF16 元素。按 16 元素对齐无需填充。以下偏移相对同一行起点。

| 逻辑输出 | 起点 B | 长度 B | 首个消费者 |
|---|---:|---:|---|
| q_proj | 0 | 24,576 | 卷积 |
| k_proj | 24,576 | 24,576 | 卷积 |
| v_proj | 49,152 | 24,576 | 卷积 |
| g_proj | 73,728 | 24,576 | 门控 Norm |
| f_a_proj | 98,304 | 256 | f_b_proj |
| b_proj | 98,560 | 192 | 递推 raw_beta |

前三段连续，IR 的 qkv_stack 描述逻辑组合。v6 已在此处计入卷积读取 73,728 B，不增加拼接写入。卷积输入和返回的同型转换不增加额外缓冲区。f_b_proj 读取 f_a 并输出独立的 96 × 128 BF16 矩阵，gate_heads 与其共用存储。raw_g 使用 f_b 的结果，门控 Norm 使用合并投影的 g_proj，两个 gate 分属不同消费者。

**必须区分两次复制语句。** 递推先写独立的 recurrent_tmp，再从该结果向预分配的 core 复制一次，每层读写各 24,576 B。其后门控 Norm 就地更新 core，末尾 copy_ 为自拷贝，不额外计费。flatten 的连续视图沿用 core。v6 IR 仍将 recurrence.cast_back、output_gated 和 flatten 关联到同一 storage ID。该逻辑别名不足以覆盖实现中的临时输出。开发账目单列 `runtime.copy_to_core`，它只表示一次调用方复制事件，未新增 IR 算子。将来接入时须保留递推内部读取的已知零，显式表达复制与两块存储的关系。

### 8.3 条件增量与原有小计

| 开发账目归属 | 每层新增读 B | 每层新增写 B | 保留的原有访问 |
|---|---:|---:|---|
| q_proj 代表合并投影 | 14,336 | 98,752 | 六个投影各自的参数读取 |
| f_b_proj | 256 | 24,576 | f_b 权重 |
| recurrence.gate_bias | 24,576 | 0 | dt_bias 的 49,152 B |
| recurrence.beta_sigmoid | 192 | 0 | 只补 raw_beta |
| recurrence.cast_back | 0 | 24,576 | 递推已知内部零读取 |
| runtime.copy_to_core | 24,576 | 24,576 | 独立事件，无对应 v6 叶 |
| o_proj | 24,576 | 14,336 | o_proj 权重 |
| **合计** | **88,512** | **186,816** | |

各行的零仅表示该方向没有新增访问。保留卷积历史、递推状态和索引、已计的 QKV 边界，以及门控 Norm 的输入、gate、权重、rstd 与结果读写。F07-B 的 8 次 prefix 引用替换与 61 次 Attention delta 输入对应本批 69 个输出，后续消费留在 AttnRes。四场景的本批账目一致。

| 69 层单步 Decode | 读 B | 写 B |
|---|---:|---:|
| v6 已知小计，含权重、状态和已有激活 | 61,721,169,576 | 456,181,632 |
| 本批激活增量 | 6,107,328 | 12,890,304 |
| 条件合并小计 | 61,727,276,904 | 469,071,936 |

以上为单次融合边界的必要逻辑读写。按 BV 分块重复的载入、物理 HBM 访问、编译后行为均未计量。每层原有读写小计按叶保留，null 与已知零分开。审计保持 selected=false，不回填产品。

### 8.4 局部存活区间

采用调用内事件序号 0–7，依次为合并投影、f_b 投影、预分配 core、卷积、递推、临时输出复制、门控 Norm 和 o_proj。按显式申请至最后必要使用的半开区间计算，输出保留至模块末。

| 缓冲区 | 区间 | 有效 B |
|---|---|---:|
| merged | [0,7) | 98,752 |
| raw_gate | [1,5) | 24,576 |
| core | [2,8) | 24,576 |
| conv_out | [3,5) | 73,728 |
| recurrent_tmp | [4,6) | 24,576 |
| rstd | [6,7) | 384 |
| projected | [7,8) | 14,336 |

在递推事件 4，前五块同时占用的局部有效载荷为 **246,208 B**。core 在首次填入之前已经分配。合并投影即使只剩 g_proj 仍有用途，也需保留整行。区间不推断 Python 引用释放、分配器保留、流间重叠和实际释放时刻。输入、持久状态、参数与内部工作区不在此局部口径中。该值不乘 69，不作全模型临时峰值。

### 8.5 复现与验收

先按第 4 节和第 6.3 节复核 F07-A、F07-B。复跑可替换 D 为新目录。

```bash
set -e
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/kda/final
mkdir -p "$D"
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_kda_activation.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene.json"
done
.venv/bin/python evals/m2/audit_f07_kda.py "$D" \
  --inventory outputs/m2f07/inventory/verified --attnres outputs/m2f07/attnres/final
sha256sum "$D/baseline.json"
```

标准库脚本逐场景复核 4,416 个叶的旧读写、F07-B 两端调用、投影偏移、复制归属与每步缓冲区集合。baseline 与 repeat 字节一致，baseline SHA-256 为 `4fca50d2c7975e4ebd7332cee3f454f55aee24d1aebd0ff888ceb2f9dd996946`。篡改选择标志、消费者、卷积旧读取、beta 偏移、复制归属、复制写量、临时区间或全模型峰值的 8 个样例均被拒绝。

建议 F07-E 核验 24 层 MLA 的投影、吸收变换、RoPE、缓存写入与输出边界，沿用 F03 已计计划和 F07-A 单次工作区算例，分离中间读写和重复加载。随后继续 dense、Embedding 等剩余区域与跨模块存活分析。F07、Q05 和 M2 仍开放。

## 9. F07-E MLA 激活、NoPE 与工作区（2026-12-24）

### 9.1 路径与来源

本批复用第 1 节固定 v6，限定单行普通 BF16、Q-LoRA、无 DSA、单 rank、有效 slot、Triton MLA。核对第 3、7、…、91 和 92 层共 24 层，每层 46 个叶。保留 72 个 unsupported 和 cache_read 的 incomplete。F07-B 中本层 pre_attention.cast_back 提供输入，pre_ffn 消费 o_proj 的结果。分析独立于产品，四个条件案例均为 selected=false。

**固定 KIMI 3 主路不执行 RoPE。** 模型要求 mla_use_nope，构造时沿用 use_rope=False，rotary_emb 为空，不传旋转位置和正余弦表。保留名为 qk_rope_head_dim 的 64 维共享分量，直接参与拼接。Q 每头的 128 维非共享分量吸收到 512 维，与 64 维拼成 576 维查询。KV 每行也由 512 维归一化 latent 和 64 维未旋转的共享分量组成。维度名称不能作为执行旋转的依据。

报告列出 8 份实现的哈希及行号。K 表示固定 vLLM 的 `vllm/models/kimi_k3/nvidia/`。

| 源码 | 核验条件与结论 |
|---|---|
| K 下 model.py 745–788、1023、1050–1057 | 选择普通 NoPE MLA，传入辅助流。是否形成门投影事件还依赖量化方法 |
| K 下 mla.py 119–169、216–243、520–596、623–639 | 已创建事件且行数小于 512 时分开投影，否则合并。门控函数有独立 torch.compile 装饰，不能仅凭外部 eager 推断 sigmoid 的物化 |
| K 下 low_latency_gemm.py 936–938 | 切片权重走 low_latency_linear，可回退 F.linear。内部算法与临时开销未确定 |
| `vllm/models/common/ops/__init__.py` 5–9 和 `fused_qk_rmsnorm.py` 35–90、195–221 | 新补充两份固定源码。一个 kernel 处理 Q、KV 两个任务，内部 FP32 计算，各自分配与输入同型的输出 |
| K 下 mla.py 492–498、670–678、702–751、802–811 和 ops/fused_mla_key_concat_kv_cache.py 241–278、313–326 | 先吸收 Q，再拼接查询并原位插入当前缓存行。V 扩展用 bmm 的 out 写入预分配 attn_out |
| `vllm/v1/attention/backends/mla/triton_mla.py` 47–55、286–320、365–378 和 `vllm/v1/attention/ops/triton_decode_attention.py` 338–356、384–479、619–658 | 预置输出与 LSE，第一阶段写 FP32 Mid_O，第二阶段读取后归约 |

### 9.2 激活归属与已有读写

输入 7,168 个 BF16 元素，单次读取 14,336 B。Q/KV 行内按字节划分为 Q [0,3072)、KV latent [3072,4096)、共享 K [4096,4224)。合并投影时门占同一行 [4224,28800)，分投影时另有独立的 24,576 B 输出。分投影需要辅助流事件和未量化的投影方法。两次投影分别按边界读取原输入，不推断实际总线事务。

| 归属建议 | 每层新增读 B | 每层新增写 B |
|---|---:|---:|
| q_a_proj 代表合并输入投影 | 14,336 | 28,800 |
| 分投影时替换上行，q_a_proj 与 g_proj 两次调用合计 | 28,672 | 28,800 |
| q_norm.affine | 3,072 | 3,072 |
| kv_norm.affine | 1,024 | 1,024 |
| q_b_proj | 3,072 | 36,864 |
| output_sigmoid 仅在单独物化时 | 24,576 | 24,576 |
| gate_mul | 49,152 | 24,576 |
| o_proj | 24,576 | 14,336 |

融合门控读取 gate 与展开结果，单独物化时 gate_mul 改读 sigmoid 结果与展开结果。表中两种投影互斥。q_heads、切片、flatten 只按兼容布局下的视图处理。

| 输入投影 | sigmoid 中间量 | 24 层激活增量读 B/token | 24 层激活增量写 B/token |
|---|---|---:|---:|
| 合并 | 融合 | 2,285,568 | 2,608,128 |
| 合并 | 单独物化 | 2,875,392 | 3,197,952 |
| 分开 | 融合 | 2,629,632 | 2,608,128 |
| 分开 | 单独物化 | 3,219,456 | 3,197,952 |

以上只覆盖本批补充的逻辑边界，不含分片工作区和初始化。基准场景的 v6 原有 24 层读写小计为 11,266,972,032 / 7,994,880 B，含已有权重、激活和缓存。以下访问保留原归属。

- W_UK、W_UV 使用同一 kv_b 权重的互斥视图。q_absorb 已读 12,607,488 B、写 98,304 B，v_expand 已读 12,681,216 B、写 24,576 B。两个 Norm 的参数读取仍在各自 affine。
- q_concat 已各读写 110,592 B，qk 已读查询一次。kv_concat 已读 1,152 B，cache_append 已读 INT64 slot 8 B，latent_kv_write 已写 1,152 B。没有额外整段缓存复制。
- 每层 cache_read 按 N=S+1 读取 1,152 × N B，加上 4 × ceil(N/5760) B 的请求块表与 4 B 长度。该项继续为已知小计，不叠加六组重复加载。
- pv 已写 98,304 B latent 和 192 B LSE。后续输出消费仍在 AttnRes。每层初始化有效载荷为 98,496 B，未确定实际清零流量。

### 9.3 工作区与使用区间

沿用 F07-A 单次样例，设 M=N、SM 上限不截断、无滑窗、非 batch-invariant。scratch 中的局部步骤 0–3 为初始化、第一阶段、第二阶段、V 扩展。Mid_O 每个非空分片各读写 196,992 B，申请量按全部分片计。这里各分片均有效。

合并投影路径另给出从输入投影到输出投影的有序使用区间 ordered_usage。每块按分配至最后必要使用计，别名不叠加。步骤 5 拼接时首次同时使用 6 块存储，步骤 7 的第一阶段首次出现最大字节数。此时 gate 仍引用整个合并行，28,800 B 合并行、24,576 B attn_out、110,592 B 查询与 F07-A 三缓冲区同时存在。局部合计为 262,464 B 加 Mid_O 容量。

| 场景 | 分片 | Mid_O 每次读和写各 B | 合并路径局部峰值 B |
|---|---:|---:|---:|
| first | 1 | 196,992 | 459,456 |
| baseline / rate | 8 | 1,575,936 | 1,838,400 |
| history | 16 | 3,151,872 | 3,414,336 |

S=0 仍为纯 Decode 边界算例。辅助流分投影的重叠区间未知，ordered_usage 留 null。局部使用不包含外部输入、权重、KV 池、内部重排、分配器预留或最后必要使用之后的引用保留。不乘 24，不推断全模型峰值或 HBM 流量。

### 9.4 复现与核验

先完成第 4 节与第 6.3 节。新来源清单 `evals/m2/mla_activation_sources.json` 复用原 Apache-2.0 LICENSE，另外两份文件从固定提交逐文件校验。缺失时可给首条命令追加 `--fetch`。复跑可将 D 改为新目录。

```bash
set -e
.venv/bin/python -m model2hardware.linear_path_sources --mla-activation
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/mla/verified
mkdir -p "$D"
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_mla_activation.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene.json"
done
.venv/bin/python evals/m2/audit_f07_mla.py "$D" \
  --inventory outputs/m2f07/inventory/verified --attnres outputs/m2f07/attnres/final
sha256sum "$D/baseline.json"
```

四场景逐层复核 1,104 个叶的旧值、前后 AttnRes 调用、四个互斥条件及分片存储。baseline 与 repeat 字节一致，基准 SHA-256 为 `bb09dbe9d88bd7ec08a1a2a86a4271c72c40812addfa05e8326bec25fe293464`。改变速率不改变每步数值。独立脚本拒绝了 9 份篡改样例，覆盖旋转标志、消费者、缓存旧写入、共享段偏移、归一化写量、分片写量、合并区间、辅助流区间及全局峰值。

下一批建议 F07-F 核对 Embedding、第 0 层 dense MLP、输出及元数据等剩余边界。汇总独立审计前需复核跨区域唯一归属与未覆盖项。F07、Q05、M2 仍开放，产品接入另行评审。

## 10. F07-F 剩余边界与算子归属（2026-12-24）

### 10.1 核验范围

从 F07-A 扣除 B～E 的模块，余下元数据 4 个、Embedding 1 个、第 0 层 dense 15 个、最终 Norm 6 个、LM head、logits 处理与采样各 1 个。保留全部 29 个叶的 v6 状态、原值、已知小计和 storage ID。唯一 unsupported 是 `metadata.addressing`。以下为未选择的条件案例，使用单行、TP=1、普通 eager、无草稿、无额外提示嵌入或多模态覆盖的直接文本入口。模型允许传入已计算的嵌入，不能假定所有运行方式都会执行直接查表。

复用固定 M0、F04、F06 和 dispatch 来源收据。报告逐文件记录 11 份 vLLM 源码的摘要和行号。以下路径相对于固定快照的 `vllm/`，GPU 路径相对于 `v1/worker/gpu/`。

### 10.2 每步激活访问

| 事件 | 条件新增逻辑读 / 写（B） | 归属及排除项 |
|---|---:|---|
| 输入 ID 转 long | 4 / 8 | INT32 转 INT64，单列运行时事件 |
| embedding.lookup | 8 / 14,336 | 读索引、写 BF16 隐藏行。v6 已读权重行 14,336 B，首个 AttnRes 负责下一次消费 |
| gate_proj 代表合并投影 | 14,336 / 135,168 | 输入取第 0 层 pre_ffn 输出。gate、up 各 33,792 个 BF16，按偏移共享一个输出，up_proj 不另收激活 |
| situ.cast_back 代表 CUDA SiTU | 135,168 / 67,584 | 12 个逻辑叶共用融合边界，FP32 内部算术不推出独立数组 |
| down_proj | 67,584 / 14,336 | 输出供第 1 层 pre_attention 的 delta 使用，不重复计 F07-B 消费 |
| 非分片选行 | 14,344 / 14,336 | 最终 AttnRes 输出行加 INT64 索引。假设高级索引物化，最终 Norm 对选中行的读取沿用 v6 |

依据为 `models/kimi_k3/nvidia/model.py` 第 225–305、793–817、951–957、1011–1018、1194–1210、1632–1644 行，`model_executor/layers/vocab_parallel_embedding.py` 第 90–91、527–530 行，`activation.py` 第 184–202 行，GPU `model_runner.py` 第 1703–1751 行。三份 dense 权重各 484,442,112 B 已计。dense 增量读写各 217,088 B。按合并投影、SiTU、down 三步的必要使用，输入和 delta 各用一步，合并结果与 SiTU 输出各跨两步，局部最大为 202,752 B。

最终 Norm 沿用 v6 的输入、权重、输出边界。融合条件见 `kernels/vllm_c.py` 第 15–44 行，其他 provider 内部物化仍未知。沿用 F04 的 LM head 和两级贪心归约。163,840 个 BF16 logits 与恒等处理结果共用存储。按投影、分块、最终归约三步，必要使用量依次为 14,336 + 327,680、327,680 + 160 × (4 + 8)、1,920 + 8 B。局部最大为 342,016 B，止于 INT64 结果。两个局部峰值不相加，不覆盖框架持有的额外引用或异步释放。

### 10.3 元数据与采样边界

- F06 已计位置和长度生成、块表收集与槽位映射。令 P = ceil((S+1)/5760)，已知读写分别为 96 + 4P 和 56 + 4P B。history、position、length 的语义节点不推断额外物化。根据信息不足保留未知项。
- GPU `model_runner.py` 第 1473–1496、1572–1591 行和 `input_batch.py` 第 426–469、488–514 行给出无草稿时的合并调用。请求映射、两项 logits 前缀、查询末端、序列长度和提示长度共读 8 + 8 + 4 + 4 + 4 B，写一项 INT64 logits 索引 8 B。仅有上一生成 token 且 S ≥ prefill_len 时另读 8 B、写 4 B。S=0 不假定已有上一生成 token。
- GPU `sample/sampler.py` 第 130–160、340–357 行分别选取位置和输入 ID，两个 eager 索引事件合计读 28 B、写 12 B。`sample/gumbel.py` 第 239–243、272–275 行的映射、温度、种子、位置字段宽度为 8、4、8、8 B。仅列源码字段，不按 160 块放大或认定编译后实际读取。索引初始化、主机传输、持久更新和采样后处理未计。

### 10.4 复现与独立核对

先按第 1～9 节准备四场景与重复基准。独立脚本从项目根运行，直接读取 A～F 报告和固定源码。

```bash
P=outputs/m2f06/integration/consumer/verified
D=outputs/m2f07/remaining/verified
mkdir -p "$D"
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_remaining_activation.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene.json"
done
.venv/bin/python evals/m2/audit_f07_remaining.py outputs/m2f07
sha256sum "$D/baseline.json"
```

基准 SHA-256 为 `4b96c44d3667956553e4a94e4fd593eb6f6412fc415b0c691601529d2db1b532`。重复导出字节一致，速率变化仅影响输入摘要。余下 29 个叶的原有已知读写小计在 S=0、4096 时为 3,802,522,348 / 344,004 B，S=8192 时各多 4 B。不得将这组旧值加回产品。

四场景逐 ID 对账，B～F 依次为 5,218、5,428、4,416、1,104、29 个算子。合计 16,195 个，无遗漏或重复。349 个 unsupported 分别来自 MoE 276、MLA 72 和元数据 1。另行注入 11 处单项错误均被拒绝，覆盖成员与交接、旧值、条件、偏移、重复收费、局部与全局峰值、来源摘要及采样读取。

下一批建议 F07-G 核对各条件能否同时成立、跨模块访问事件的唯一归属与存活区间。算子分区完整仍无法证明访问完整。全模型临时峰值和物理流量保留 null，F07、Q05、M2 仍开放。

## 11. F07-G 跨模块条件、交接与存活区间（2026-12-24）

### 11.1 条件相容性

仅复用本规格第 1～10 节的固定证据，保持 `selected=false`。普通单行 BF16 eager、直接文本、TP/PP/DP=1、无 SP、无投机、无在线量化覆盖、有效 Decode 槽。S=0 只检查边界。AttnRes 要求成功执行共同的原位更新契约，不指定实际后端。MoE 取 Marlin W4A16 Standard、同步 NoDPEP、归约直接写目标，排除 F07-C 的复制对照。采用 CUDA SiTU、vllm_c RMSNorm，KDA 取普通合并投影、Triton 递推及原位门控 Norm。没有验证 GPU 准入或实际执行。

**在这些条件下，24 层 MLA 采用分投影。** 固定运行时 `vllm/models/kimi_k3/nvidia/model.py` 第 1023、1050–1057、771–788 行创建并传递辅助流。以下三份补充对照均来自既有收据，路径相对 `vllm/model_executor/layers/`。

- `linear.py` 第 1595–1636、745、689、439、248、294–297 行表明 KimiK3MergedQKVGateLinear 继承 LinearBase，初始化时解析量化方法。
- `quantization/base_config.py` 第 311–362 行在没有在线配置时保留 checkpoint 方法。`quantization/mxfp4.py` 第 92–106 行的普通 Linear 分支返回 UnquantizedLinearMethod。这里沿用 C11 规范化后的 MXFP4 配置。
- 结合 F07-E 的 `mla.py` 第 216–243、119–127、554–587 行，有辅助流且为该方法时创建事件。单行小于 512，QKV 与 gate 两次调用各读输入一次。能否并发完成不影响调用数。独立编译的 sigmoid 仍有物化与融合两个互斥条件。合并投影和对应的有序峰值不参加本批汇总。

### 11.2 新增激活账目

每对数字为单请求每步逻辑读、写字节。脚本从各批逐操作计划生成完整 owner 名，出现重复即拒绝。所有非零增量对应 v6 的 unknown 或 incomplete 方向，另有 69 次复制到 core 和 1 次最终隐藏行选取，作为运行时事件单列。原有权重、路由消费、状态、缓存、最终 Norm、LM head、采样归约均保持旧归属。

| 区域 | 新增读 B | 新增写 B |
|---|---:|---:|
| AttnRes | 16,930,816 | 5,347,328 |
| MoE 直接归约 | 49,647,616 | 47,339,520 |
| KDA | 6,107,328 | 12,890,304 |
| dense | 217,088 | 217,088 |
| Embedding 写行、最终选行读写 | 14,336 | 28,672 |
| MLA 分投影、融合门控 | 2,629,632 | 2,608,128 |
| **融合门控条件小计** | **75,546,816** | **68,431,040** |
| **改为单独物化 sigmoid 后的小计** | **76,136,640** | **69,020,864** |

两种情况各有 1,947 和 1,971 个归属项。差额为 24 × 24,576 B 的写入和再读。上述范围仅包含激活数据，未加入 token 转换、索引、采样控制、专家排序、初始化、Mid_O 读写或硬件重复加载。基准 v6 已知读写小计 137,575,447,316 / 464,532,292 B 与原始 Artifact 根节点逐项相符，单列保存。新增小计不写入产品，不能代表完整流量。

### 11.3 跨区域存活

以事件 0 表示查表，2j+1 表示第 j 次 AttnRes，2j+2 表示其结果交给 Attention、FFN 或最终选行。187 次调用各有一条输入交接和一条输出交接。新交接只登记首个消费区域，后续 prefix 反复读取由各次 AttnRes 自身负责。MLA 入口有两个读者，MoE 有路由、降维和共享投影三个读者。其他入口各一次。

- 边界事件采用半开区间。普通向量从生产事件保留至下一事件结束。首次 embedding 保留到第 0 层 pre_ffn 改指向前。第 12k 层 attention 输出从事件 48k+2 持有至下一次 pre_ffn 替换前，最后一段止于事件 374。与 F07-B 的调用使用区间相比，此处显式保留旧引用跨越替换前的 Attention 调用，依据 `model.py` 第 924–957、902–921 行。
- 8 个槽共用 114,688 B，计入 [1,374)。在仅跟踪交接向量和该缓冲区的离散事件模型中，最大为 4 个 ID、157,696 B，首次在事件 2 出现。事件仅表示区域级持有关系，未给出 kernel 内精确时序。
- 另取 93 个 Attention 和 93 个 FFN 的内部事件，每次保留一份 prefix 和整块缓冲区，共 129,024 B。只叠加同一事件的局部对象。KDA 递推时 246,208 B，dense 的 SiTU 时 202,752 B，MoE 两块同时申请的工作区 311,296 B。MLA 阶段一取 query、attn_out、latent_out、lse 和 mid，共 233,664 + 196,992 × splits B，沿用第 3 节未截断样例。辅助流中的 gate 和输入持有情况未加入。边界事件与内部采样分别报告。

| S | splits | 186 处内部采样的最大已列载荷 B |
|---:|---:|---:|
| 0 | 1 | 559,680 |
| 4,096 | 8 | 1,938,624 |
| 8,192 | 16 | 3,514,560 |

未计入的对象可能同时存活。辅助流进度、共享分支重叠、分配器预留、锁、额外引用和真实释放时点均未确定。全局临时峰值、完整激活访问和物理流量继续为 null。

### 11.4 复现

先按第 4～10 节生成 A～F。每个场景按 A 至 F 原始 JSON 的 SHA-256 二进制摘要依次拼接后再取 SHA-256，与代码内固定摘要比对。重复场景使用基准摘要。独立检验读取原始 F06-I04 核对根值，并逐事件重建活跃集合。

```bash
set -e
R=outputs/m2f07
D=$R/chain/verified
mkdir -p "$D"
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_activation_chain.py "$R" "$scene" --output "$D/$scene.json"
done
.venv/bin/python evals/m2/audit_f07_chain.py "$R" --inputs outputs/m2f06/integration/consumer/verified
sha256sum "$D/baseline.json"
```

基准 SHA-256 为 `194c82d4a6f17bbcb053905d16741417d9ef19404eb78d786d5b8a00f9363723`。四场景对账通过，重复基准字节一致，速率仅影响来源摘要。独立复核拒绝 13 处单项篡改，覆盖原值、归属、交接、区间、引用、物化、来源及未知峰值。

产品接入决策已采纳，实施进度见 [F07 接入规格](M2_F07_INTEGRATION_SPEC.md) 第 11 节，融合基准人工审阅通过，F07 在显式 v7 范围内关闭，Q05 和 M2 仍开放。
