# M3 C 离线交付验收

日期：2026-12-04。状态：**离线范围的自动化技术核验完成，人工图审待 Reviewer 签核**。

本批执行 [M3 总规格](M3_INTERACTION_EXPORT_SPEC.md) 的 A01～A12，对既有 C3 部分 Artifact 的数据传递、交互和离线交付进行验收。未修改模型公式、产品 schema/CLI、依赖或渲染模板；未将 C4 独立审计值并入报告。HTTP 服务及其安全用例按用户已确认范围顺延。人工操作与签核入口见 [M3 C 审阅指南](M3C_REVIEW_GUIDE.md)。

## 交付对象

本次重新导出至 `outputs/m3c/kimi3_decode_m3c/`，重复导出的四文件逐字节一致，也与 M3 B 最终包相同。共享入口仍为 [previews/kimi3-decode.html](../previews/kimi3-decode.html)，无需替换相同字节或升级模板版本。源代码基于 `ab3d7082e8feeec132029e054fb5dde95735bfe7`，本批增加的测试、审计脚本和文档随 M3 C 任务提交；该 SHA 不是本批提交号，实际提交见 Git 历史。

| 项目 | 固定基线 |
| --- | --- |
| 模型 | `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c` |
| 运行时来源 | vLLM v0.34.0，`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` |
| 场景 | 单步 Decode，B=1，历史 S=4096，目标单请求 20 Token/s，greedy/argmax |
| 契约与内部格式 | `0.1.0-draft.1`；`m3-view-2-experimental` / `m3-export-2-experimental` |
| 分析边界 | `partial / not_verified`；运行时绑定为空，器件建议不可用 |

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `analysis.json` | 171445506 | `e13f5ef2734d29241e73c09e608fb92046a454806ea225b2075417d5e44dd692` |
| `nodes.csv` | 71667545 | `7802b9820f51679d7fa7900135f4f64efaff137b671a4c5d12e538e7e3ebdc50` |
| `report.html` | 17414994 | `887352aaeb3d2f656067b94dd3dd25219f2c3f7a852526dd736c0e28bb452179` |
| `export_manifest.json` | 45542 | `64c737aca7dea7f107b829100f74e719c1021024566d3eb28d3ce0e1125422e0` |

## 验收对照

表中“通过”限自动化技术检查，不代替 A12。测试文件均位于 `tests/`；浏览器记录均位于 `outputs/m3c/validation/`。

| ID | 结果 | 用例与证据 |
| --- | --- | --- |
| A01 输入边界 | 通过 | `test_report_bundle.py`、`test_m3_acceptance.py`：版本、引用/环、重复键、非有限数、超限及读取期间输入变化均拒绝，错误不发布报告；模型/合成用途在浏览器中区分 |
| A02 层级交互 | 通过 | `test_presentation*.py` 保留全部父路径、层号、阶段直属模块；小图与真实图双浏览器下钻、检索/分页、树、返回、层跳转；真实图补测鼠标拖拽、视口历史恢复、适应图与复位 |
| A03 数据与控制边 | 通过 | 手写测试覆盖 fan-out、跨层、边界、独立控制和投影环；全部 23561 条关系与展示记录核对；合成边界夹具验证跨页控制、箭头和完整关系详情。真实 C3 显式控制依赖为 0，不伪造控制边 |
| A04 Tensor/storage | 通过 | 全量 18954 Tensor、18142 storage 的原始字段回读一致；测试区分逻辑/存储 shape、三类 dtype、未知/标量与别名；138 个无 Tensor 引用 storage 可检索 |
| A05 状态与汇总 | 通过 | 单测与合成浏览器检查分别覆盖 known 0、unknown、unsupported、incomplete 小计、缺失指标、analysis=null；筛选不改父级原始指标 |
| A06 精确数值 | 通过 | 隔离夹具显示 `9007199254740993`、多精度、长文本、`10.125` Token/s；大/小报告 HTML、JSON、CSV 下载与伴随文件逐字节一致 |
| A07 运行时/器件 | 通过 | 真实报告空映射/空目录保留原因；隔离多节点绑定、后代绑定、未知条件与嵌套证据可访问。真实绑定数量仍为 0，未替换为 C4 selected 或实测结论 |
| A08 离线能力 | 通过 | Chromium / Firefox 均仅复制 HTML 到临时目录、断网打开；检索、详情、深层导航和下载可用，外部请求和控制台错误为 0；缺少解压 API 显式失败 |
| A09 完整性与确定性 | 通过 | `audit_delivery.py` 全字段审计、重复导出四文件一致；浏览器损坏块失败测试；单测覆盖字段篡改、记录缺失及导航改变，不只比对哈希 |
| A10 安全与失败恢复 | 离线项通过；HTTP 项顺延 | 标签、`</script>`、图片注入不执行；javascript/data/file、协议相对及带凭据链接不成为可点击外链；合法 HTTPS 需主动点击且隔离 opener。写失败不发布半包、不删除无关文件；不同内容/符号链接拒绝覆盖。未实施 HTTP 路径、目录、Host 测试 |
| A11 真实规模 | 通过 | 真实大包启动、层 0/1/24/92、KDA/MLA/MoE/AttnRes、全局搜索及下载均回归；记录文件大小、耗时、SVG 规模和 Chromium JS heap，未展开全图 |
| A12 人工图审 | 材料就绪，待签核 | 概览、模块节点/连线详情、未知项、Tensor/storage、窄屏截图，以及原始 JSON 指针和数值见审阅指南。AI 未读取截图或宣布视觉通过 |

超限输入单测固定断言产品上限为 256 MiB，再以缩小阈值验证拒绝路径，不声称运行了一个超 256 MiB 的真实报告。注入测试是已列输入的回归，不构成对任意恶意 HTML 的通用安全认证；不要打开来源不可信的报告文件。

## 全量数据审计

新增开发入口 [evals/m3/audit_delivery.py](../evals/m3/audit_delivery.py) 只读取指定本地报告，检查清单哈希、规范化 JSON/CSV、HTML 分块长度/哈希和内嵌下载字节，再逐字段还原节点、Tensor、storage、指标及 evidence 引用。导航、关系、检索、边界和绑定记录与当前展示索引实现全量比对。

真实结果为 `outputs/m3c/validation/data_audit.json`：18392 节点、18954 Tensor、18142 storage、98563 指标、23561 关系、3307 evidence、2197 view、556 数据块；三个检索集分别完整覆盖节点、Tensor、storage。`review_items` 提供关键记录及原始 JSON 指针，便于审阅。

该审计证明交付过程保留已有分析，不独立证明模型公式或索引算法正确；独立手写期望值仍由单测提供。开发审计结果为实验性格式，不是新增产品契约。单个报告文件上限 256 MiB，单块上限 8 MiB、声明的解压总量上限 1 GiB；全量回读需要额外内存。

```bash
.venv/bin/python scripts/export_m3.py outputs/m2c3/kimi3_decode.json --output-dir outputs/m3c/kimi3_decode_m3c
.venv/bin/python evals/m3/audit_delivery.py outputs/m3c/kimi3_decode_m3c --output outputs/m3c/validation/新的审计文件.json
make check
.venv/bin/ruff check evals/m3/*.py
.venv/bin/ruff format --check evals/m3/*.py
sha256sum -c previews/SHA256SUMS
```

审计退出 0 表示数据检查通过，1 表示失败；结果必须写入报告目录外的新路径，不覆盖旧记录或跟随符号链接。导出入口和错误码不变，同目录只有四文件完全一致才接受复跑。

## 浏览器记录与性能条件

测试工具使用已批准的隔离 Playwright 1.56.0，不加入项目依赖。浏览器为 Chromium 141.0.7390.37、Firefox 142.0.1；Python 3.12.14。宿主 Linux 5.4.0-216-generic、4 路 Intel Xeon Platinum 8260、192 逻辑 CPU、`MemTotal=2112183060 kB`，非独占资源。smoke 视口 1440×1000，interaction 1600×1000，窄屏 680×900。

| 实测操作 | Chromium | Firefox |
| --- | ---: | ---: |
| 新浏览器上下文启动 | 0.5172 s | 0.4498 s |
| JSON 下载 | 3.1360 s | 3.7564 s |
| CSV 下载 | 1.3578 s | 1.6351 s |
| HTML 下载 | 0.3137 s | 0.3198 s |
| 同一上下文模块/层交互范围 | 0.1498～0.2441 s | 0.2592～0.3944 s |

这些是本机无头浏览器观察值，不是推理时延或跨机器保证；新上下文不等于清空 OS 文件缓存，交互计时包含等待和可能的块缓存命中，部分检查并行运行。未建立硬性秒数门槛。Decode 图为 100 个节点框、600 条绘制边、1807 个 SVG 元素；未绘制的关系仍在完整列表。Chromium 下载后 JS heap used 为 40114504 B，不是整个浏览器 RSS 或峰值内存；Firefox 未采集对应堆指标。

有效记录按 HTML 哈希关联：

- `kimi3-smoke-{chromium,firefox}.json`：真实大包、逐字节下载、解压能力/损坏块失败路径。
- `kimi3-final-interaction-{chromium,firefox}.json`：真实交互、指针平移、历史视口与截图对应关系。较早的 `kimi3-interaction-*` 保留为补测前记录。
- `synthetic-smoke-*`、`synthetic-interaction-*`：analysis=null 小图，HTML SHA-256 为 `9473efcdefe81888b8ec7e60cad8c710981dee3e8b9589b2b105999320a7c668`。
- `boundaries-interaction-*`：新版隔离边界夹具，HTML SHA-256 为 `cde9870644d426604d61560046c1707d5e777e9d1ca153ad3062b989a1e4471b`，含非整数速率与危险链接用例；不能对旧 M3 B 夹具套用新增断言。

本批新增 15 项测试，工程检查共 467 项通过，Ruff/格式与 mypy 通过；`evals/m3` 的四份脚本显式指定文件另行静态检查，目录参数会被项目 Ruff include 范围跳过。截图和机器记录留在 `outputs/m3c/`，不提交全部产物；只按现有精选预览白名单共享 HTML。

## 剩余关口

Reviewer 需按审阅指南确认层次、箭头可辨识性、密集边可读性、详情与窄屏体验。当前仍使用确定性直线连边，没有绕障布线，不能用箭头 DOM 检查替代可读性判断。图审发现的问题应保留报告哈希和节点 ID，再修改和复验；不得把待审项直接置为通过。

HTTP 服务/模式继续顺延；M0/M2 的语义、格式、完整容量/流量缺口和 M4 需求/静态运行时整合仍在原规格追踪。M3 C 技术核验完成不等于完整 M3 图形验收、模型分析完成或 M5 首版发布。
