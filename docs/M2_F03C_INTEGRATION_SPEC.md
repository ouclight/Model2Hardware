# M2-F03-C · Triton MLA 产品接入规格

2026-12-22 · 用户已整组采纳 F03-D01～D05。C01（C1）配置兼容、C02（C2）缓存与调用边界和 C03（C3）吸收投影已实施，C04（C4）技术核验完成，2026-12-23 用户确认基准 HTML 人工审阅通过。技术依据见 [F03-A/B](M2_F03_MLA_SPEC.md) 第 2、3、6 节。继承 [F02](M2_F02_CONVOLUTION_SPEC.md) 已验收的 v2 KDA 计划。所有预期值只适用于固定 KIMI 3 文本单请求、单步 Decode。

## 1. 已采纳决策

| 编号 | 实施方案 | 对用户的影响 |
| --- | --- | --- |
| F03-D01 | 通过现有 `--runtime-profile` 显式启用独立 v3 计划，保留默认、C5、v2 | 可复现旧数值，v3 继续包含 69 层 KDA |
| F03-D02 | 首批限定 SM100 条件案例、Triton MLA、BF16、有效 INT64 slot。页长与 SM 数保持未指定 | 无需填写具体 GPU 或池规模，FlashInfer 仅作审计对照 |
| F03-D03 | 接入 24 层有效 KV 容量、拼接插入及 MLA 调用边界。每次调用对有效数据计一次 | 显示唯一逻辑读取，六组重复加载和分片工作区留在独立审计 |
| F03-D04 | 单独核验并接入冷加载共享 kv_b 的驻留量与两次 BMM 的边界读写 | 可区分权重、状态和每步流量，重载副本及其他投影留 F05/F07 |
| F03-D05 | 分配置、缓存、投影、交付四步验收，按三个场景独立对账，最终离线 HTML 单独人工审阅 | 保留历史报告，不自动更新预览，不继承 F02 图审 |

## 2. 配置与证据

- C1 已新增 `evals/m2/kimi3_runtime_mla.json`，profile 为 `kimi3.decode.unsharded.kda_conv_mla.v3`，plan 为 `kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_v3`。沿用 Artifact `0.1.0-draft.1`、现有 CLI 和指标。C1 只接配置，沿用 `m2-resource-3-kda-conv`。C2、C3 分别使用 `m2-resource-4-mla-cache`、`m2-resource-5-mla-projection` 区分不同计费范围。C2 为中间验证版本，C3 为拟交付版本，报告保留各自版本。
- 从冻结的 v2 设置逐字段派生，仅将 `mla_attention_backend` 设为 `TRITON_MLA`，新增固定条件标识 `mla_case=k3_dense_triton_bf16_cold_v1`。顶层 `decode_backend=auto` 保留普通 K3 路径，KDA 后端及 INT32 状态索引保持原样。MLA 的 INT64 slot 独立记录在条件清单。严查键、值、类型、profile 哈希、快照和 plan 的对应关系。scenario 与 build-kimi3 同步校验，禁止根据机器或模型名自动切换。显式冲突、未知版本或证据错配整批拒绝。
- 固定第 1 节所引 F03-A/B 的模型与 vLLM commit、收据及案例哈希，复用 F02 全部条件。要求 B=1、TP/PP/DP/PCP/DCP 均为 1、普通 eager、非投机、非 batch-invariant、NoPE、无滑窗及额外覆盖、单行因果有效长度 N=S+1，S 不含当前 token。假定可用的 Triton 实现、BF16 查询/缓存和普通同类型投影边界，禁止推导所有内部累加精度。每项分别注明静态证据、分析假设和未验证部署条件。
- 仅要求可用的相容分页布局，按 vLLM 与内核各自规则验证。框架块需为 16 的正倍数，内核按实际页长与 stride 访问。无具体值时保持 `cache_block_size=null`，不生成物理页数、尾部字节或固定分片数。要求有效页表覆盖全部 N 项，slot 非负且命中最后一个位置。无运行时数据时将这些条件标明为假设。
- 抽取图与来源的只读核验逻辑。现有 `audit_mla` 要求完整 v2 Artifact，不能直接作为 v3 构建前置步骤。产品不得读取 outputs、加载外部 wheel 或执行上游代码。验证配置解析的 24 个 MLA 层、各自头部、别名、控制边及消费者，末尾 91、92 均须出现。任何必需证据缺失或拓扑矛盾均不得发布部分构建结果。

## 3. C2 缓存与调用边界

每层记 E=2×(512+64)=1152 B，Q=96E=110592 B。所有流量以 B/步计。以下名称相对于对应层的 attention。逻辑归属用于解释开销，不改变执行顺序或数学算子。

| 区域 | 唯一归属叶节点 | 读 B | 写 B | 对应边界 |
| --- | --- | ---: | ---: | --- |
| 拼接插入 | q_concat | Q | Q | q_absorb 输出与 q_shared 输入，写 packed 查询 |
| 拼接插入 | kv_concat | E | 0 | 归一化 latent 和共享分量，不单独物化拼接临时量 |
| 拼接插入 | cache_append | 8 | 0 | 仅一次 INT64 slot 读取，保留 metadata 控制边 |
| 拼接插入 | latent_kv_write | 0 | E | 只写当前槽，绝不复制历史 |
| MLA 读取 | cache_read | NE | 0 | 含当前位置的唯一 KV 数据，页表和长度元数据另留未知 |
| MLA 读取 | qk | Q | 0 | 再读 packed 查询，KV 已归 cache_read |
| MLA 读取 | pv | 0 | 98304 + 192 | BF16 latent 输出和运行时 LSE 写入各一次 |

- 拼接插入区还含 cache_format、query_format，共 6 个叶。仅相同 BF16 且无转换时两者无独立读写。读取区另含 score_scale、valid_positions、softmax 下 max/shift/exp/sum/divide 和 latent_values，共 11 个叶。内部数学结果不收独立边界流量，V 复用 K 前 512 维。两区通过 packed 查询和缓存交接，不跨调用消除生产写与消费读。
- 上表列已知贡献。cache_read 读需标记 incomplete，页表、seq_lens 和 scale 的未核量不填零。LSE 是实际输出，DCP=1 不增加合并读取。slot 和 LSE 用运行时专属访问项标明来源，不伪造 IR 边。Mid_O、zeros 初始化、临时复制、峰值和设备事务不在本批边界内。不能据内部零值推断工作区为零。
- 现有 cache_format、query_format、cache_read 为 unsupported。保留支持状态、算术未知和原因，新增条件化访问证据，解释仍未核验的精度或实现细节。不得因获得部分字节数将整个算子或全图改为已支持。复用区域校验时按类型分派，不能沿用 KDA 的 FP32 状态、正索引、公式链接或假设。
- latent_kv.before 与 latent_kv_write.out 共用同层 latent_kv.storage。核对前后形状 [1,S,576]、[1,N,576]，只把更新后 NE 作为 incomplete 有效驻留小计。cache_append.out 和 cache_read.out 不另增持久容量。父级按 storage 并集去重，不跨层共享。完整混合池与寻址元数据归 F06。

## 4. C3 吸收投影

依据 F03-B 第 6.3 节和固定 K3 nvidia/mla.py 493～498、703～725、751。核验每层 kv_b_proj 原始头部、运行时普通未量化 BF16 冷加载、首次绑定、同 dtype、无 DCP gather。核对连续 [24576,512] 基址与两个非连续视图的 shape、stride、offset 和不交叠覆盖。严禁以 checkpoint 字节直接推导运行驻留量。

| 节点 | 读 B/步 | 写 B/步 |
| --- | ---: | ---: |
| q_absorb | 24576 输入 + 12582912 权重 | 98304 |
| v_expand | 98304 输入 + 12582912 权重 | 24576 |

每层按一个 25165824 B 的 bank 驻留，两个视图共用原 storage，w_uk、w_uv 加载期变换每步仍为零。q_absorb 写与 q_concat 读分别归属，pv 写出 latent 后由 v_expand 读一次。完整权重重载、预处理副本、库内部重排和其他投影不补值。若证据不能支持该条件链，保留 C2 范围，阻止 C3 验收。禁止用“额外视图零字节”推出“全部副本为零”。

## 5. C4 验收基线

以下为设计基线。C2、C3 对账结果分别见第 7、8 节。C1 不产生这些新增数值。根节点三项均为 known_subtotal，完整 value 仍为 null。v2 基数依次为 503663016、454459392、493817728 B。C2 每层新增读取 NE+222344、写入 210240、有效驻留 NE。C3 在 C2 每层再加读取 25288704、写入 122880、驻留 25165824。每层增量乘 24 后只加一次 v2 基数。

| 范围 | S | 目标 Token/s | 根读 B/步 | 根写 B/步 | 根驻留 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 | 4096 | 20、40 | 622273128 | 459505152 | 607091584 |
| C2 | 8192 | 20 | 735519336 | 459505152 | 720337792 |
| C3 | 4096 | 20、40 | 1229202024 | 462454272 | 1211071360 |
| C3 | 8192 | 20 | 1342448232 | 462454272 | 1324317568 |

1. C1 验证新旧 profile、场景往返、来源替换和错配拒绝。新计划计费前与 v2 数值一致。默认、C5、v2 各自重建 JSON/CSV 字节基线，F03-A/B 审计仍可复跑。
2. C2 用小例验证首槽、页边界两侧、非连续页号、有间隙的 stride、无效 slot 和页表不匹配。对 24×17 个叶逐笔对账。构造末层断边、旧计划冲突、重复加载 V、重复写历史和混用 INT32 的负例。
3. C3 独立核验 24×2 个投影叶、视图偏移/步长错误、重叠和错误头部。三个场景均检查 456 个叶的两个方向、直接父级汇总、持久 storage 集合及 69 个 KDA 层不变。目标速率翻倍不改变每步字节。S 增 4096 时根读和驻留各增 113246208 B，根写不变。
4. C4 使用独立公式验证三场景及重复导出，核对 Scenario、JSON、CSV、HTML 内嵌下载与抽样节点详情。保持 MAC、FLOPs、partial、not_verified、空 runtime bindings 和未知项可见。双浏览器离线回归后，由 Reviewer 单独审阅新报告。产物使用 outputs/m2f03/integration/ 下的新子目录。M4、F05～F07 及全模型验收另行跟踪。

## 6. C01 实施与实跑记录

[运行命令](DEVELOPMENT.md#f03-c3-显式-triton-mla-配置) 使用现有入口。新增配置和条件清单均按固定字节校验。场景保留 F02 条件证据并补充 MLA 条件清单摘要、slot 存储类型和适用假设。顶层静态配置不证明 vLLM 已实际运行。两份配置文件的 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| `evals/m2/kimi3_runtime_mla.json` | `c06ec27e9f596f67edfbcaad864733da9f379effc4dd2eca73eb5c3da266c000` |
| `evals/m2/kimi3_mla_conditions.json` | `6a34fc919ede68d2a7e89f9a1224e3879fce0d2dfbc4bc8df11a688c0ead5397` |

`mla_conditions.py` 复用固定收据，核对来源和 24 层权重头部、控制边、形状、消费者及同层别名，拒绝跨层错误共享。F03-A/B 复用同一只读图检查，两份审计的 JSON/CSV 重跑字节一致。v3 的 cache_format、query_format、cache_read 解释已选条件，三个边界仍 unsupported，读写仍 unknown。

正式目录为 `outputs/m2f03/integration/configuration/verified/`。baseline 与 repeat 的 JSON/CSV 完全相同。基准场景与上级目录独立生成的 scenario.json 一致，validate 往返字节一致。此前上级目录 baseline 是调整边界说明前的中间结果。

| 基准文件 | SHA-256 |
| --- | --- |
| `baseline/kimi3_decode.json` | `e8d55ac9efbf03c48bff29fc7efe4d836379387a463b9e5342a207d54402e82c` |
| `baseline/kimi3_decode.nodes.csv` | `b19c170b031ecd64fc28d598e40333eee58225b782a555d178b7986394c55be7` |

基准、速率翻倍、历史翻倍分别对应第 5 节三组输入。每组 18392 个节点、511 个未支持算子，98563 项指标与同场景 v2 的值、已知小计、单位、状态、精度和公式引用一致。根读、写、驻留已知小计维持 503663016、454459392、493817728 B，完整值为空。默认、C5、v2 各自重建的基准 JSON/CSV 与历史字节一致。C1 无新 HTML 验收。同一 v3 profile 后续进入 C2 和 C3，保留上述文件作为历史核对依据。

## 7. C02 实施与验收记录（2026-12-22）

C02 时仅显式 v3 使用 `m2-resource-4-mla-cache`。产品从固定配置、源码收据、权重头部和当前图核对 24 层，不读取审计产物。运行步骤见 [开发文档](DEVELOPMENT.md#f03-c3-显式-triton-mla-配置)。

- `mla_cache.py` 在写入容量前核对两区共 17 个叶的输入、输出、父级、形状、消费者及已有访问计划。检查状态前后角色及唯一别名，拒绝额外 storage 归属。读取、插入分别计一次；状态前后 stored_shape 表示 [1,S,576] 和 [1,S+1,576] 两个活动视图，完整池容量保留未知。
- `resource_analysis.py` 按原有直接子节点与 storage 并集汇总。Softmax 的五个子算子无调用边界外的独立访问，对应模块读写为条件 known 0。cache_read 读为 incomplete，有效 KV 进入已知小计。工作区初始化、实际分片和设备事务未计。cache_format、query_format、cache_read 保持 unsupported。
- 页表和 slot 由场景条件约束。小例独立验证页边界、无效槽、页表错配及带间隙的元素步长。未给产品虚构物理地址或默认页长。

正式目录为 `outputs/m2f03/integration/cache/verified/`。下表为根节点已知小计，三个完整值均为空。全部场景维持 18392 个节点、511 个未支持算子、partial / not_verified 及空 runtime bindings。

| 子目录 | 历史长度 | 目标 Token/s | 读 B/步 | 写 B/步 | 驻留 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 509026920 | 459505152 | 493845376 |
| baseline | 4096 | 20 | 622273128 | 459505152 | 607091584 |
| rate | 4096 | 40 | 622273128 | 459505152 | 607091584 |
| history | 8192 | 20 | 735519336 | 459505152 | 720337792 |

[独立核验脚本](../evals/m2/audit_f03_cache.py) 逐项比对 JSON 和 CSV、408 个叶的 816 项读写、状态及父级增量。baseline、rate、history 分别与对应 C1 的 98563 项指标核对。first 与同场景 v2 核对 98539 项；可见长度为 1 时，每层 Softmax max 无比较，按原有规则省去 24 条零特殊操作记录。所有场景的算术计数、69 层 KDA 和区域外指标保持原值。默认、C5、v2 基准重新构建的 JSON/CSV 与历史字节一致。

基准场景与独立 scenario.json 一致，validate 往返和 repeat 重建均字节一致。基准产物摘要如下。

| 文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `b1c9ce3f88be8a55edc4566aa83fba19258ec8f797f38ce0b66a0dcef8d91252` |
| baseline/kimi3_decode.nodes.csv | `a3bb7c9fa0dee2f0a0441ea614394d5cfb8fadd6e0f9177c5aaec6e9aa2795ad` |

C2 产物保留作 C3 的差异核验基线。

## 8. C03 实施与核验记录（2026-12-22）

仅显式 v3 采用 `m2-resource-5-mla-projection`。[投影实现](../src/model2hardware/mla_projection.py) 先核对 24 层头部、量化配置更新、普通未量化线性层路径、图边和旧计划，再统一写入容量与访问计划。固定条件为 TP=DCP=1、BF16 连续冷加载、同类型首次绑定且无 gather。运行驻留结论依赖这些条件，权重头部单独不足以证明。

按元素计，W_UK_T 的形状、步长、偏移分别为 [96,128,512]、[131072,512,1]、0，W_UV 为 [96,512,128]、[131072,1,512]、65536。每个头的两个连续区间首尾相接，合计覆盖原始 [24576,512]，无重叠或空洞。两视图不新增 storage，加载期变换每步仍为零。按第 4 节的两个 BMM 边界，24 层相对 C2 合计增加读 606928896 B/步、写 2949120 B/步、驻留 603979776 B（576 MiB）。重载副本、库内部重排、物理访存、完整池及工作区仍未核定。

正式目录为 `outputs/m2f03/integration/projection/verified/`。以下均为根节点已知小计，完整值仍为空。

| 子目录 | 历史长度 | 目标 Token/s | 读 B/步 | 写 B/步 | 驻留 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 1115955816 | 462454272 | 1097825152 |
| baseline | 4096 | 20 | 1229202024 | 462454272 | 1211071360 |
| rate | 4096 | 40 | 1229202024 | 462454272 | 1211071360 |
| history | 8192 | 20 | 1342448232 | 462454272 | 1324317568 |

四组分别与第 7 节同场景对照。独立脚本核对 JSON/CSV、456 个叶的 912 项读写、父级汇总和持久 storage 去重。四组 storage ID 集合不变，只有 24 份 kv_b_weight 记录变化。算术计数和 69 层 KDA 指标不变。仍有 18392 个节点、511 个未支持算子，保留 partial / not_verified 和空 runtime bindings。独立场景与基准一致，重复构建 JSON/CSV 及 validate 往返字节一致。

| 文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `522992c161fffa1dbf2564d84dc2797f7731f80fde9207fdd9dc76bc77fbd14a` |
| baseline/kimi3_decode.nodes.csv | `84f0002d689b0dea43166c27fb4ce6d46ed1e79021db7a545719d361514c578d` |

默认计划、C5、F02 v2 重建的基准 JSON/CSV 分别与历史文件逐字节一致。复现见[开发文档](DEVELOPMENT.md#f03-c3-显式-triton-mla-配置)。C04 交付记录见第 9 节。C03 不改变 UI 或 previews，不关闭 F03/M2。

## 9. C04 离线交付与人工审阅

2026-12-22 技术核验通过。2026-12-23 用户在本次对话中确认 **F03-C04 人工审阅通过**。F03 在固定 v3 条件和已核验范围内关闭。仅适用的文件为 `outputs/m2f03/integration/acceptance/baseline/report.html`，SHA-256 为 `f57784970b675254e27eeece4471efb32129a0b1079b788d830d6ddcac601e9c`。复制这一个文件即可离线打开。未更新 `previews/`。F02 人工结论不适用于本报告。

### 人工审阅路径

1. 从请求进入 Decode，检查历史 4096、目标 20 Token/s 及第 8 节 baseline 行的三项小计。确认部分分析、未核验及未知总量均清晰可辨。
2. 进入第 3 层（零基）MLA，沿箭头查看缓存更新、读取和投影。查看 `cache_append` 的 8 B 索引读取及 `cache_read` 的 4719744 B 读取小计，确认后者仍提示总量未知。`latent_values` 不重复读取缓存。
3. 检查 `q_absorb`、`v_expand` 各自的 6291456 MAC 和 12582912 FLOPs、两者的不同读写量及同一份 25165824 B 权重。跳转到第 92 层，检查选中层和详情标识一致。查看运行时对照中尚无静态绑定的提示。
4. 检查窄屏抽屉、长标签、箭头方向、连线遮挡及展开后的公式说明。截图位于交付目录下的 `review-chromium/` 和 `review-firefox/`，各 49 张。按交互记录中的节点 ID 与截图名对应。反馈请附报告摘要前缀、节点 ID 和浏览器。人工审阅浏览器未指定。原始技术回执不回写，结论不扩展至其他场景、实际 GPU 执行或 M2 全量验收。

### 技术核验范围

- 第 8 节 baseline、rate、history 分别导出，各 601 块、18392 个节点、98563 条指标、0 条运行时绑定。每组由 CLI 独立生成 Scenario。逐项对照 C03 产物、JSON/CSV、HTML 内嵌数据和展示记录。复建基准再导出，四文件字节一致。
- 独立核对每场景 456 个叶的读写、父级与驻留集合。每层两个投影各为 96 × 128 × 512 MAC，QK 与 PV 分别为 96 × 576 × (S+1)、96 × 512 × (S+1) MAC，FLOPs 为各自 MAC 的两倍。首槽 S=0 另做公式回归。
- Chromium 141.0.7390.37 和 Firefox 142.0.1 分别断网打开三份独立 HTML，下载 JSON、CSV 和 HTML，校验摘要。六次均无外部请求或控制台错误。缺失原生解压 API 及损坏索引均能明确报错。
- 基准报告两端各核验 16 项交互、18 个 KDA 样例、11 个 MLA 样例。MLA 层内检查 34 条内部连线和 12 条边界连线。技术记录为 `acceptance.json` 及各场景的 `delivery-*`、`smoke-*`、基准的 `interaction-*` 文件。浏览器结果独立保存，不回写导出清单。以上不代表实际 GPU 执行、视觉签核或完整模型验收。

### 复跑

从仓库根目录执行。浏览器工具按[复现说明](REPRODUCIBILITY.md#可选浏览器功能验收)单独准备。下列命令用新目录重建输入。已有 C03 四组输入时可将 P 换为 `outputs/m2f03/integration/projection/verified` 并跳过 build-kimi3。

```bash
set -e
D=outputs/m2f03/integration/acceptance-rerun
P=outputs/m2f03/integration/projection-rerun
B=.browser-venv/bin/python
profile=evals/m2/kimi3_runtime_mla.json
for spec in baseline:4096:20 rate:4096:40 history:8192:20 repeat:4096:20; do
  IFS=: read -r name history rate <<< "$spec"
  args=(--runtime-profile "$profile" --history-tokens "$history" --target-tokens-per-second "$rate")
  .venv/bin/model2hardware build-kimi3 "${args[@]}" --output "$P/$name/kimi3_decode.json" --nodes-csv "$P/$name/kimi3_decode.nodes.csv"
  .venv/bin/python scripts/export_m3.py "$P/$name/kimi3_decode.json" --output-dir "$D/$name"
  if [[ "$name" == repeat ]]; then continue; fi
  .venv/bin/model2hardware scenario "${args[@]}" --output "$D/scenario-$name.json"
  .venv/bin/python evals/m3/audit_delivery.py "$D/$name" --output "$D/delivery-$name.json"
  for browser in chromium firefox; do
    "$B" evals/m3/browser_smoke.py "$D/$name" --browser "$browser" --result-json "$D/smoke-$name-$browser.json"
    if [[ "$name" == baseline ]]; then
      "$B" evals/m3/browser_interaction.py "$D/$name" --browser "$browser" --result-json "$D/interaction-$name-$browser.json" --screenshots "$D/review-$browser"
    fi
  done
done
.venv/bin/python evals/m2/audit_f03_delivery.py "$D" --inputs "$P"
make preflight M0_REPORT_DIR="$D/preflight"
```
