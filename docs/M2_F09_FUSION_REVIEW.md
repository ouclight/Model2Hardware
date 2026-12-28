# M2-F09-M · KIMI 3 Decode 融合区域的数据移动

2026-12-25，基于显式 v19（`172da62`）的独立静态核验。**187 次 AttnRes 和 185 次 SiTU 的独立激活读写均已有计费归属。** 在本批的固定条件和唯一边界计费口径下，无需再追加读写。显式 v20 在 Tensor 与存储详情说明内部结果的用途和实际出口，保留无法核验的物理流量与峰值。

## 1. 核验范围与依据

模型提交 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。继承 F07 与 F09-L 条件。单行、单步、普通 eager BF16 文本 Decode，TP/PP/DP=1，无 SP、投机、辅助采集或专用 Decode。原生调用、布局与设备条件假设成立。两案只改变 MLA sigmoid 的物化方式。本批 FFN 限于 dense、共享和选中专家的 SiTU 及其两侧数据交接。未扩展到所有归一化、路由与量化路径。

| 固定源码 | 支持的判断 |
|---|---|
| vllm/models/kimi_k3/nvidia/model.py 874–921、1241–1305 | 调用时序、块槽位、前缀替换与末次输出 |
| 同目录 ops/attn_res.py 67–166、182–249 | Triton 的写出目标为有 delta 时的 prefix、保存时的块和本次输出。多来源时的 prefix 重载不另计外部输入 |
| csrc/kimi_k3/attn_res_kernel.cu 327–361、455–477、498–520、761–879、968–1027 | native 路径将更新值写回原前缀，按条件保存块并写结果。内部重排与局部暂存未产生独立的语义输出缓冲区 |
| vllm/model_executor/layers/activation.py 184–202、fused_moe/activation.py 361–379、fused_moe/experts/marlin_moe.py 111–169 | 普通 CUDA SiTU 分配同型结果，选中专家传入已有 intermediate_cache2。排除分解执行、量化输出和 masked 版本 |
| csrc/activation_kernels.cu 484–517、1041–1058 | 普通 situ_and_mul 逐行读取 Gate、Up，局部 float 运算后只写结果。beta=4，linear_beta=25。逻辑表达式与实际指令数分开 |

保留 AttnRes native 和 Triton 的共同边界。第 0 层 pre_attention 无历史块，Triton 跳过打分。native 源码有权重预加载，编译后实际读取仍未知。既不额外收费，也不对所有实现断言该读取为零。

## 2. 每步访问和归属

表中读写仅含各调用的激活边界。AttnRes 权重读取另列。上下游投影、查表、最终 Norm 等节点的已有费用不并入本表。

| 区域 | 调用 | 逻辑算子 | 激活读 B | 激活写 B | 每次出口有效 B |
|---|---:|---:|---:|---:|---:|
| AttnRes | 187 | 5218 | 16930816 | 5347328 | 14336 |
| 首层 dense SiTU | 1 | 12 | 135168 | 67584 | 67584 |
| 共享专家 SiTU | 92 | 1104 | 2260992 | 1130496 | 12288 |
| 选中专家 SiTU | 92 | 1104 | 18087936 | 9043968 | 98304 |
| 合计 | 372 | 7438 | 37414912 | 15589376 | 各调用分开 |

### 2.1 AttnRes

每行 V=7168×2 B。每次调用由 cast_back 统一承担激活读写。读为当前前缀、b 个历史块和可选 delta，写为本次输出、可选原位更新和可选保存块。187 次调用共读 816 行历史块、更新 178 次、保存 8 次、替换前缀引用 8 次。558 个权重读取叶另保留 7999488 B。即使结果仅供内部计算使用，权重输入仍有读取费用。

- 第 0 层 pre_attention 读 14336 B，写 28672 B，包含首个保存块。
- 第 12 层 pre_attention 读取旧槽 0、前缀和第 11 层 FFN 输出，写回前缀、槽 1 和输出，读写各 43008 B。随后的 pre_ffn 改用 Attention 输出，读取槽 0、1，写 14336 B。引用替换不另收复制。
- 第 92 层 residual.add 归最终 AttnRes。最终调用读 143360 B，写 28672 B。后续 final_norm 仍保留自身消费。

5218 个算子分为 4650 个内部结果、187 个视图或直通结果（186 个 weights_view 和 1 个 prefix_only）、187 个出口、178 个原位更新、8 个保存块和 8 个引用替换。weights_view 与 softmax.divide 共享存储 ID。前缀和保存块的运行时归属另行记录，不能将语义存储 ID 数量等同于分配次数。

### 2.2 SiTU

每次 12 个逻辑算子中，11 个内部结果只在融合区域内使用。Gate/Up 两个逻辑视图按行共享投影存储，gate_proj 已收整块写入。SiTU 的 cast_back 读取整块并写出一份 BF16 结果，down_proj 消费这份结果。选中专家复用 workspace13 前 98304 B，不另申请一份激活。区分加权输出复用的 workspace2。

372 次调用共包含 6685 个内部计算结果和 187 个视图或直通结果。**无新增独立写出**仅约束这些结果，不能将原有 unknown、incomplete、片上容量、重复加载或溢出改成已知零。

## 3. 复核方法

`evals/m2/f09m_v19_inputs.json` 固定 16 个场景的 SHA-256。脚本从调用次序独立构造预期拓扑，对照各算子的输入、消费者、逻辑形状、别名、读写状态、计费规则及已知小计。两案各 8 个场景共核对 119008 个算子实例。逐场景结果相同，公共清单只输出一份。

```bash
.venv/bin/python -m evals.m2.audit_f09_fusion --jobs 4 \
  --output-dir outputs/m2f09/fusion/replay
```

需恢复固定来源、F01 类型表与 v19 产物。使用新目录复跑。正式目录为 `outputs/m2f09/fusion/verified/`。regions.csv 的 read_B 和 write_B 记录每次调用的外部激活计费，output_B 仅指本次返回结果。leaves.csv 的激活字节空格表示该行不单独承担激活账目。两张表按 owner 关联，不能相加。

| 文件 | SHA-256 |
|---|---|
| regions.csv | `4f84aafc675952839b30a1eee4acf8f919144a3fe472641ac0f482a1c36f031d` |
| leaves.csv | `5df959a9aa2f1e3255b46c0d661812d367008bf2e5a1a50aef2b69638490f992` |
| summary.json | `c68c0760c3aab89fb2856cac1e61ca99637336dd25dfb203d2404629d7f48085` |

## 4. v20 接入决策（2026-12-28 已整组采纳）

| 决策 | 建议 |
|---|---|
| F09-M-D01 | 两案显式继承 v19，绑定普通融合 SiTU 与 AttnRes 共同边界，独立公式版本。不选择实际 AttnRes 后端 |
| F09-M-D02 | 187 个 AttnRes 出口显示条件 BF16 [1,7168] 的有效容量与本次读写分解。分别说明前缀更新、引用替换和槽写入，保留 558 笔权重读取 |
| F09-M-D03 | 185 个 SiTU 出口按 dense [1,33792]、共享 [1,6144]、选中 [16,3072] 标注条件 BF16 存储与有效容量，说明 Gate/Up 的单次计费及 workspace13 复用 |
| F09-M-D04 | 内部计算与视图解释融合归属，沿用原有存储 ID、算术和访问指标。保留独立存储未知、partial、not_verified 和全局峰值未知，避免把内部结果逐项计入容量 |
| F09-M-D05 | 核对 16 个新场景、33 组历史配置、重复生成、往返、导出和双浏览器下载。抽查第 0、12、92 层、末次 AttnRes 和三类 SiTU。融合基准独立图审 |

## 5. 显式 v20 接入与验收

### 5.1 复现与结果解释

显式 v20 继承 v19 的全部条件，增加 `fusion_case=k3_attnres_situ_boundary_v1`，公式版本为 `m2-resource-32-fusion`。默认计划不变。使用固定来源在仓库根目录运行，复跑使用新目录。物化案改用 `kimi3_runtime_fusion_materialized.json`。

```bash
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_fusion_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output outputs/replay-f09m/kimi3_decode.json \
  --nodes-csv outputs/replay-f09m/kimi3_decode.nodes.csv
.venv/bin/python scripts/export_m3.py outputs/replay-f09m/kimi3_decode.json \
  --output-dir outputs/replay-f09m/report
```

`fusion_storage.py` 复用 AttnRes 调用顺序，核对 SiTU 数据依赖、Gate/Up 的共享视图与单次写入、Down 消费、558 笔权重读和出口的旧费用。全部通过后才更新 Tensor 和关联存储。保留存储 ID、算术和逻辑访问指标。

| 条件 BF16 出口 | 个数 | 存储形状 | 每次有效容量 B | 规则 |
|---|---:|---|---:|---|
| AttnRes | 187 | [1,7168] | 14336 | F-C-ATTNRES-1 |
| 首层 dense SiTU | 1 | [1,33792] | 67584 | F-C-SITU-1 |
| 共享专家 SiTU | 92 | [1,6144] | 12288 | F-C-SITU-1 |
| 选中专家 SiTU | 92 | [16,3072] | 98304 | F-C-SITU-1 |

出口容量只描述返回值。一次 AttnRes 写入还可包含前缀和块槽更新。SiTU 的选中专家出口复用 workspace13。内部计算与视图指向所属的 cast_back，独立存储和内部重读仍未知。保留 partial、not_verified，未据此推断峰值或物理流量。

### 5.2 数据对账

`evals/m2/audit_f09_fusion_product.py` 使用第 3 节的独立清单和 v19 原件逐场景重建预期字段。每案覆盖 S=0、4096、5758～5761、8192（20 token/s）以及 S=4096（40 token/s）。每个场景核对 7438 个输出，存储总数保持 17033。16 个场景共 1574704 行指标与 v19 一致。CSV 只变更计划名与根节点证据引用。

| 融合基准文件 | SHA-256 |
|---|---|
| analysis.json | `4a313e811bb98c7ba6660d9b641caa2add535278eacbd13b3399871c3cf6959b` |
| nodes.csv | `44dc6be297b22193837f9d78d22bb8047d09c304ebe3760f132dc8194241c401` |
| report.html | `b07b61ea0eee4514e303df745fd3b4ecdfb24cf080105525ba7e32e955f04103` |

33 组历史配置的场景、JSON 和 CSV 与原件逐字节一致。两案基准重复生成、往返和重复导出一致。六份离线报告均通过 Chromium 和 Firefox 加载与下载核验。对两案基准另做交互测试，每种浏览器每案各核对 301 个详情样例。验收回执为 `outputs/m2f09/fusion/acceptance/acceptance.json`，可用 `.venv/bin/python evals/m2/audit_f09_delivery.py outputs/m2f09 --version v20` 复核。

### 5.3 待人工审阅

本次只审阅 `outputs/m2f09/fusion/acceptance/fused/baseline/report.html`，S=4096，单请求目标 20 token/s。v19 的审阅结论独立保留。

1. 检索 Tensor `kimi3.decode.baseline.decode.layer.012.pre_attention.cast_back.out`。核对 BF16 [1,7168] 返回值 14336 B 与读写各 43008 B 的分解。同层 pre_ffn 显示引用替换，无额外复制。
2. 查看同层 score_product 的权重读取，检查 weights_view 与 softmax.divide 共享存储。核对第 0 层首个前缀直通、第 92 层 residual.add 归最终调用及 final_attnres 的读写。
3. 分别查看第 0 层 ffn.situ、第 12 层 ffn.shared.situ、第 92 层 ffn.selected_experts.situ 的 cast_back.out。按第 5.1 节核对容量和复用说明，确认内部乘法未增加独立写出。
