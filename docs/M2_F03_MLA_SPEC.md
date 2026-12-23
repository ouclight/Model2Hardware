# M2-F03 · KIMI 3 潜空间 MLA Decode

2026-12-22 启动。F03-A 先在已验收的 F02 v2 场景上做只读审计。核验维度、有效数据和后端筛选条件。产品继续保留原有未知值、公式版本、空 runtime bindings 和 partial / not_verified。本页 A/B 独立审计未选择后端。C1 新增的显式条件仅用于独立 v3 计划。

## 1. 范围与入口

- 固定 KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`、vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。单请求、单 token、普通因果 Decode，TP/PP/DP/DCP/PCP 均为 1。沿用 F02 显式条件，额外核算案例要求有效 cache slot、普通 BF16 默认 dtype、无额外后端覆盖、滑窗、ALiBi、logit cap、KV connector 或特殊布局。SM100 家族为条件案例，未探测设备。
- 当前审计只接受匹配 `evals/m2/kimi3_runtime_conv.json` 的 v2 计划。按配置扫描 93 层，零基 MLA 为 3、7、…、91 和 92。最后两层连续，不能只按每四层选择。69 个 KDA 层不在本批计费范围。
- `scripts/audit_kimi3_mla.py` 验证固定模型、源码、场景和每层 kv_b 头部，核对真实 IR 的关键形状、消费者、逻辑别名、四类收缩算子的 MAC 与 FLOPs、两类加载视图的每步转换零值。生成独立 JSON 和逐层 CSV，原 Artifact 只读。当前分析没有执行 vLLM、PyTorch、GPU 或 Profiling。

## 2. 固定证据

路径相对于固定 vLLM 仓库，行号按原始文件。M0、C14 和 F02 的收据继续复用。新增 [F03 收据](../evals/m2/mla_sources.json) 包含 6 份实现和原 LICENSE。每份上游文件均按固定 Git 树、文件大小、blob 和 SHA-256 校验。

| 源码 | 本批使用的证据 |
| --- | --- |
| `vllm/models/kimi_k3/nvidia/mla.py` 162–165、319–335、419–438 | selector 使用 latent 宽度、默认 dtype、cache dtype、本地头数和 dense MLA 标志。cache spec 只有一个 KV 头 |
| 同文件 445–475、492–515、707–751、753–812 | 加载期拆分、两次 BMM、普通 cache 读视图、融合拼接插入和 forward_mqa 顺序 |
| `vllm/models/kimi_k3/nvidia/ops/fused_mla_key_concat_kv_cache.py` 241–272 | 非 FP8 分支以 ql_nope.dtype 分配连续逻辑查询并原位更新 cache。BF16 cache 本身无法证明 ql_nope.dtype |
| `vllm/model_executor/layers/attention/mla_attention.py` 416–431、1802–1832 | kv_b 取权重后转置、view、split，公共 head size 列表包含 576 |
| `vllm/v1/attention/selector.py` 109–201、`backends/registry.py` 76–94 | 用户显式指定时才将块大小传入筛选。按 KV 类别的覆盖优先于全局设定 |
| `vllm/platforms/cuda.py` 94–130、424–525 | SM100 家族的候选顺序，显式选择失败抛错，自动模式按校验结果选有效优先项 |
| `vllm/v1/attention/backend.py` 99–141、282–373、853–855 | 框架块与 kernel 块的倍数条件、通用校验和 DCP 下返回 LSE 的条件 |
| `vllm/v1/attention/backends/mla/flashinfer_mla.py` 41–89、193–251、289–303、391–453 | 头数分块、共享工作区、dtype、能力、页大小、NoPE 宽度及调用参数 |
| 同目录 `triton_mla.py` 41–81、112–155、201–218、288–370 | 框架块限制、工作区拆分、KV 视图与 decode_attention_fwd 调用 |

## 3. 数值口径

令 S 为当前 token 之前的有效历史长度，H=96，潜空间秩 R=512，共享维度 D=64，NoPE 宽 P=128，值宽 V=128。NoPE 路径保留共享维度，不作旋转。打分缩放用 P+D=192，实际 latent QK 收缩宽度是 R+D=576。以下均为单步、单层。1 FMA = 2 FLOPs，MAC 单独列出。

| 对象 | 公式 | S=4096 |
| --- | --- | ---: |
| 新增有效 KV | 2(R+D) B | 1,152 B |
| 更新后有效 KV | 2(S+1)(R+D) B | 4,719,744 B |
| 拼接查询，条件为 BF16 | 2H(R+D) B | 110,592 B |
| W_UK_T / W_UV 逻辑操作数，条件为 BF16 | 2HPR / 2HRV B | 各 12,582,912 B |
| q_absorb / v_expand | HPR / HRV MAC | 各 6,291,456 MAC |
| QK | H(S+1)(R+D) MAC | 226,547,712 MAC |
| PV | H(S+1)R MAC | 201,375,744 MAC |

`kv_b_proj.weight` 头部是 [24576,512] BF16。IR 中两个视图共用逻辑 storage，加载时的转换不向每个 token 重复收费。消费 GEMM 仍要访问操作数。固定实现可跳过已预处理的权重，普通路径先调用 `get_and_maybe_dequant_weights`，再拆分并经 `replace_parameter` 绑定。不能仅由 IR 共享推出实际零副本，也不能将 bank 与两个视图各收一份驻留容量。

一个请求的 KV 由所有查询头共享。当前项写入一次，旧状态不会因逻辑追加而整段重写。QK 使用整条 latent + shared，PV 只使用 latent。二者共享有效 KV 区间，是否重复取数需要结合具体 kernel。有效数据、逻辑访问、物理 HBM 流量、完整池与临时峰值分开。保留 `cache_pool_B`、`cache_read_B`、`physical_kv_b_copies`、`actual_scratch_B` 和 `selected_backend` 为 null。

## 4. 候选与建议

在上述 SM100 条件下，自动选择的 dense 顺序为 FLASHINFER_MLA、TOKENSPEED_MLA、CUTLASS_MLA、FLASH_ATTN_MLA、FLASHMLA、TRITON_MLA。本批只深入第一项与可直接审查的 Triton 参考路径。未核验中间四项能否通过，不推断第一项不可用时一定回退到 Triton。

| 条件 | FLASHINFER_MLA | TRITON_MLA |
| --- | --- | --- |
| BF16 查询与 cache，head size 576 | 显式支持两种 BF16 输入，继承的 head size 列表含 576，P=128 满足组合条件，要求设备 major=10 | BF16 在两个列表内，head size 列表为空表示本层校验无限制，设备校验返回 true |
| 显式框架块大小 | 32 或 64 的正整数倍 | 16 的正整数倍 |
| 未指定框架块大小 | 通过这一项过滤，实际页长未知 | 同左 |
| 96 个查询头 | tile=64，96 不是 64 的整数倍，包装层请求 cute-dsl | 进入时使用实际查询头数，底层 kernel 仍待核验 |
| 工作区 | DCP=1 无 LSE 返回请求，共享 int8 workspace 请求 128 MiB，已有更大缓冲可复用 | 非 batch-invariant 且无滑窗时，拆分数为 min(next_power_of_2(max(1, floor(max_seq_len/512))), 2×SM 数)。单行每个 split 的 FP32 logits 为 196,992 B |

不把 FlashInfer 的共享工作区乘以层数。Triton 工作区按最大需求预留、按调用取用，不将当前有效长度直接当作最大预留长度。以上均未验证外部库安装、编译可用性和执行结果。

**建议下一批优先核验 Triton 的实际读写与分页**，因为固定仓库暴露了 split、KV 切片与工作区的直接调用。保留 FlashInfer 为优先级对照，继续核验 `requirements/cuda.txt` 声明的 flashinfer-python 0.7.3 和 cute-dsl 的实际限制。此研究顺序不改变产品默认后端。只有在确认实际兼容性和需要选择的参数后才提交接入方案。

## 5. 复现与后续关口

从仓库根目录运行。若未保留历史输出，先按 [F02 开发命令](DEVELOPMENT.md#f02-b-显式卷积配置与区域计费) 生成 v2 JSON。以下基准使用已验收报告中的等字节 JSON，复跑使用新目录。

```bash
.venv/bin/python -m model2hardware.linear_path_sources --mla
.venv/bin/python scripts/audit_kimi3_mla.py outputs/m2f02/regions/kimi3_decode.json --output outputs/m2f03/replay/mla.json --csv outputs/m2f03/replay/mla.csv
.venv/bin/python -m pytest -q tests/test_mla_analysis.py tests/test_source_bundle.py
```

正式结果在 `outputs/m2f03/selector/final/`。S=4096 时，24 层更新前有效数据 113,246,208 B，本步新增 27,648 B，更新后 113,273,856 B。目标速度从 20 提升到 40 Token/s 时边界量不变。S=8192 时更新后 226,520,064 B，单步新增量仍为 27,648 B。重复构建相同场景的审计 JSON/CSV 字节一致，逐层 CSV 回读与 JSON 一致。

末层独立负例分别改变缓存长度、断开 W_UV 别名、移除查询消费者、改写 QK MAC、向加载视图加入每步读取，均被审计拒绝。输入与正式结果的 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| F02 v2 analysis.json | `0b73f175d2d1673b30bdfaec432ac83dfee882b29daa2f582083e1eb9358b290` |
| mla_sources.json | `056608beb3258ee5a8d8ddd7d54e949a96e9967709c6383832ed64de269eebee` |
| mla.json | `caa1b8f02304125d69e59455251a0faa4a843a30017c25a137a5b52bac50dc52` |
| mla.csv | `e1d830f4e63df13113c58b939895567c45b6e5ad89a1dce749bb820e3faa02e2` |

- F03-B 核验分页与实际 cache 读取、当前 token 插入、工作区生命周期和加载副本，明确与 F05/F06/F07 的归属，形成相容条件与接入建议。
- F03-C 接入与唯一计费规则见第 6.5 节链接，C1 已完成配置兼容验证。不能把本批独立报告的小计直接叠加到产品。

## 6. F03-B 分页、访存和加载副本静态核验（2026-12-22）

沿用第 1 节。新增 [vLLM 收据](../evals/m2/mla_memory_sources.json) 和 [FlashInfer 发行包收据](../evals/m2/flashinfer_mla_sources.json)。全部数字为单请求单步条件量。只要未选后端，实际 cache 读取、完整池容量、物理副本数和峰值仍为空。以下源码行号均对应固定版本。

### 6.1 从插入到分组读取

1. K3 的 `vllm/models/kimi_k3/nvidia/model.py` 753～789 使用 NoPE，`mla.py` 148、666～715、802～811 不提供旋转位置表。保留 64 维共享数据。普通 BF16 分支进入 `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` 685～748、1329～1442。每层唯一输入为 96 组查询分量、1 份 latent 与共享分量及一个 INT64 slot，共 `97 × 576 × 2 + 8 = 111752 B`。输出含查询 110592 B 和插入 1152 B。负 slot 跳过插入，不符合本案例。slot 不沿用 KDA 的索引类型。
2. 设内核页长 P、历史 S、可见长度 N=S+1。写入按 `divmod(slot,P)` 取物理页与页内位置。读取第 t 项按 `table[t//P] × page_stride + (t%P) × token_stride` 寻址，stride 以元素计。要求 `slot = table[S//P] × P + S%P` 且前缀均有效。页号可不连续，不设页步长等于紧密排列大小。真实页表与 slot 未提供，报告中的末页序号仅为逻辑序号。
3. `vllm/v1/kv_cache_interface.py` 564～619、741～760 的 MLA 令 head_size_v=0，单头 BF16 页有效载荷为 P×1152 B。无共享且框架块与内核页相等的示例需要 ceil(N/P) 页，尾部空位为 `(-N mod P) × 1152 B`。例如 N=4097、P=32 时每层 129 页，尾部 35712 B。此处未计 page_size_padded、跨层间隙、其他请求、保留页或混合池。额外分配归 F06。
4. `vllm/v1/attention/backends/mla/triton_mla.py` 290～378 与 `vllm/v1/attention/ops/triton_decode_attention.py` 的 _page_stride、325～479、499～584、808～845 显示，单行不复制页表。96 个 Q 头共享一个 KV 头。第一阶段每组 16 头，按 32 个 token 分块，掩码排除尾部。每组加载 512+64 维，V 复用已加载的 512 维 K。每层唯一读取为 N×1152 B，按源码分组累计为其 6 倍。后者只用于分析跨组复用，不能再与前者或独立 V 读取相加。查询读取按唯一输入记录，未累计每个 split 的重复加载。元数据、scale、缓存命中和 HBM 事务均未估算。

### 6.2 工作区的三个不同量

依据上述 Triton 后端 41～83、290～323，算子 366～479、619～658 和 `vllm/v1/worker/workspace.py` 190～222。无滑窗、非 batch-invariant。M 表示 metadata.max_seq_len，实际 M 可能大于 N。

- 单次请求的 FP32 中间缓冲区为 `96 × 513 × 4 × K` B，K 为 `min(next_power_of_2(max(1,M//512)),2×SM数)`。管理器将视图按 256 B 对齐。未初始化时直接申请临时张量。
- 第一阶段写、第二阶段读分别按非空分片数 `ceil(N/ceil(N/K))` 乘 196992 B。N=M=4097 且至少 4 个 SM 时，8 个分片各有数据，读写各 1575936 B。第二阶段单独写 BF16 输出 98304 B 和 LSE 192 B，未合入 torch.zeros 初始化成本。
- 预留由 max_model_len、最大 Decode 行数和设备共同决定，工作区可复用。单次缓冲区大小不能乘 24 当峰值。生命周期、并发重叠和初始化留 F07。

### 6.3 kv_b 加载与副本

`vllm/model_executor/layers/quantization/utils/quant_utils.py` 528～550、`layers/attention/mla_attention.py` 416～431、K3 `mla.py` 445～477 和 `vllm/model_executor/utils.py` 205～254。假定普通未量化冷加载、连续 BF16 权重、目标 dtype 相同、首次绑定、无 DCP gather。原矩阵 [24576,512] 经转置、view、split 和轴交换形成下表。步长与偏移为元素。

| 视图 | shape | stride | offset |
| --- | --- | --- | --- |
| W_UK_T | [96,128,512] | [131072,512,1] | 0 |
| W_UV | [96,512,128] | [131072,1,512] | 65536 |

每层共享 25165824 B，24 层共 603979776 B。该视图变换额外载荷为零。已预处理权重可能跳过吸收，已有 Parameter 可能 copy_、重绑或迁移到独立存储。重载、量化转换和下游 BMM 重排需另证，F05 负责真实驻留去重。不得由此推断每步投影读取为零。

### 6.4 FlashInfer 外部条件

固定 requirements/cuda.txt 指向 flashinfer-python 0.7.3，发行包 _build_meta.py 标识 commit `775207deb34055667df89ed618fb4b06fc84de74`，METADATA 要求 nvidia-cutlass-dsl >= 4.8.0。仅做静态读取。vLLM 的 flashinfer_mla.py 381～459 使用标量 scale，96 头要求 cute-dsl。发行包 decode.py 转到 mla/_core.py 3076～3211、4026～4050。普通无额外特性时 cute_dsl/attention/mla_dispatch.py 35、143～149 默认 monolithic，monolithic/mla_decode.py 189～246 将 BF16 交给 mla_decode_fp16.py 3997～4078 的 can_implement。

96 头可用 128 行末块，latent=512、共享维=64、单行满足相应形状检查。内核页长必须大于 1 且整除 128。若框架块等于内核页，32、64、128 通过这两项分页检查，16 不过框架，96 不过内核。两者不相等时分别检查。设备与安装兼容性、JIT、真实页表及工作区是否够用仍待确认。128 MiB 是 vLLM 共享申请量。不能跨后端套用 Triton 读写。

### 6.5 复跑和接入建议

按 [复现文档](REPRODUCIBILITY.md#f03-b) 准备本地 wheel。正式结果取 `outputs/m2f03/memory/verified/final/`，前期目录保留。JSON SHA-256 为 `a0abea65a3d550ee57263ce59f9d067d9377e5e8c82a485d8c95db2cfbb9739b`，CSV 为 `e0fc64985aa7c88b3642eec958a49b63a4c5ec65992a26db7d80050665f72bec`。逐层核对和重复导出通过。F03-A 重跑与第 5 节哈希一致。

| 24 层合计 | S=4096，20 或 40 Token/s | S=8192，20 Token/s |
| --- | ---: | ---: |
| 单步插入 B | 27648 | 27648 |
| Triton 唯一 cache 读取 B | 113273856 | 226520064 |
| Triton 按组累计加载 B | 679643136 | 1359120384 |

[F03-C 接入规格](M2_F03C_INTEGRATION_SPEC.md) 的 F03-D01～D05 已获用户确认。C1 已接入显式 Triton MLA 条件配置，保留旧计划。插入区统一归属查询拼接和当前 slot 写入，读取区在 cache_read 唯一计费，QK 和 latent_values 复用，避免再收一次 V。有效容量按共享 storage 归属，权重、完整池和工作区分别与 F05、F06、F07 对账。FlashInfer 保留条件对照。C2 已接入有效 KV 及调用边界。C3 已接入吸收投影和共享权重驻留。C04 离线报告的技术核验已完成，2026-12-23 用户确认基准 HTML 人工审阅通过，详见接入规格第 9 节。
