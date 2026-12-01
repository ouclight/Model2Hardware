# 本地开发环境与验证

当前状态：M1-D01～D06 已由用户采纳，M2 首条部分适配链路可运行，首轮共同开发继续采用 `0.1.0-draft.1`。先读 [M1 分析规格与执行基线](M1_ANALYSIS_SPEC.md)和 [M2 实施规格](M2_MODEL_ANALYSIS_SPEC.md)；模型事实及技术缺口见 [M0 报告](M0_KIMI3_BASELINE.md)。

M2 前环境检查已于 2026-11-30 通过。日常在仓库根目录运行 `make check`，进入 M2 或更新公开来源后运行 `make preflight`；所有命令使用本仓库 `.venv`，不依赖 shell 当前激活哪个 Conda 环境。

## 建立环境

支持范围为 Python 3.12.x，包元数据明确限制 `>=3.12,<3.13`。使用仓库内虚拟环境，不安装 vLLM、PyTorch 或模型权重；已有可用 `.venv` 时不重复创建：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -e '.[dev]'
```

本次工作站实际使用 `/home/zhangds/miniconda3/envs/zeus-py312/bin/python`（3.12.14）创建 `.venv`，没有更改该 Conda 环境；其他开发者无需同一路径。若 `python3.12` 不在 PATH，使用已有 3.12 解释器的绝对路径。不要用另一个环境的裸 `pytest` 命令验证此项目。

当前 Conda 26.3.2 无需调整；base 的 Python 3.13.13 与本项目 `.venv` 可以共存。`.venv` 仍依赖创建它的基础 Python，不能删除或移动 `zeus-py312` 后指望现有 `.venv` 自行恢复；换机器或基础解释器时应重新创建环境，而不是复制 `.venv`。这是 Python [虚拟环境的标准行为](https://docs.python.org/3.12/library/venv.html)，不需要为静态分析安装完整推理环境。

`.vscode/settings.json` 提供工作区默认 `.venv` 和 pytest 配置，不修改 IDE 全局设置。若 VS Code 或兼容 IDE 先前已选择其他解释器，请执行一次 **Python: Select Interpreter**，选择本仓库 `.venv/bin/python`。已有选择不会被 `defaultInterpreterPath` 自动覆盖，见 [VS Code 官方设置说明](https://code.visualstudio.com/docs/python/settings-reference)。命令行验证不依赖 IDE 选择。

当前直接依赖固定为 Pydantic 2.12.5；开发检查为 pytest 8.4.2、ruff 0.14.10、mypy 1.19.1；构建使用 setuptools 80.9.0、wheel 0.45.1。构建工具也列入 dev 安装，保证标准安装后可离线构建。版本写入 `pyproject.toml`，不使用“最新版”的隐式语义。未创建依赖锁或 CI 配置；直接依赖固定不等于完整传递依赖锁定，换环境后须重新执行 preflight。FastAPI、matplotlib 待相关 Web/绘图工作再引入。

安装需要访问包索引；安装后本节命令均离线运行。只校验合成夹具时不需要 `sources/`。如构建依赖已预装，可使用 `--no-build-isolation --no-deps -e .` 离线安装项目本身，但这不代替依赖安装。

## 运行第一条链路

```bash
.venv/bin/model2hardware validate tests/fixtures/synthetic_decode.json --output outputs/m1/synthetic_decode.json
.venv/bin/model2hardware validate outputs/m1/synthetic_decode.json
.venv/bin/model2hardware schema --output outputs/m1/contracts.schema.json
.venv/bin/model2hardware catalog
```

也可使用 `.venv/bin/python -m model2hardware`。第一条命令读取手写合成小图，严格校验场景、层级、Tensor 引用与 DAG，再输出规范化 JSON。它不分析 KIMI 3，不运行矩阵乘，也不计算需求曲线。样例中容量数值是明确标注的手算夹具；`analysis` 为 `null`。

成功摘要包含：

```json
{
  "contract_status": "draft",
  "purpose": "synthetic_contract_test",
  "scope": "structure_only",
  "semantic_coverage": "not_verified",
  "status": "valid",
  "unsupported_node_ids": []
}
```

`valid` 仅针对结构约束。发现无法解析的算子时可保留 `unsupported` 节点，成功摘要会列出其 ID；不能据此声称模型语义完整。JSON Schema 只描述字段约束，单靠其他工具的 Schema 校验不能检查引用、循环和跨字段语义，仍须调用本项目校验器。

默认不覆盖不同内容的既有输出；同路径、同字节重复导出可成功。输出为 UTF-8、排序键、固定缩进与尾换行；不增加当前时间或随机标识。`outputs/` 全部被 Git 忽略，不能提交生成 Schema 或分析产物。M2 B 全层展开后，CLI 单文件输入上限由 8 MiB 提高为 128 MiB，仍拒绝超限输入；未改变 JSON schema 或截断图。

退出码 `0` 成功、`2` 参数/JSON/契约错误、`3` I/O 错误。错误以 JSON 写入 stderr，字段错误给出位置与类别，不回显完整输入；`--help` 为普通帮助文本。不同输出冲突时另选输出文件，保留原文件进行比较。

## 构造已确认的 KIMI 场景

需要已有的固定公开配置缓存（复现方法见 `evals/m0/README.md`）。以下 `20` 仅为命令示例，不是默认速度或用户已经设定的目标：

```bash
.venv/bin/model2hardware scenario --target-tokens-per-second 20 --output outputs/m1/kimi3_decode_scenario.json
```

可用 `--history-tokens` 修改默认历史长度 4096，用 `--sources-root` 指向另一公开缓存根目录。构造入口固定 B=1、单步 Decode、vLLM 潜在空间 MLA 和 `greedy_argmax` 边界；必须提供目标速度，不接受任意最大长度。它读取并核验固定配置的 SHA-256，从 `text_config.max_position_embeddings` 取得上限，缺失来源或摘要不符时失败。

输出是 `Scenario` 配置，不是包含 IR 的 `Artifact`，不能把该文件直接交给面向 Artifact 的 `validate` 子命令；M2 适配器将消费此场景。构造过程中已执行 Scenario 校验。计算/累加精度、cache/状态 dtype、物化与并行条件仍为带原因的未知值，选型确认不替代逐 Tensor 核验。

## 运行 M2 部分模型分析

在仓库根目录、已有固定公开来源缓存的情况下运行。`20` 仍为演示输入，不是默认目标：

```bash
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --output outputs/m2b/kimi3_decode.json --nodes-csv outputs/m2b/kimi3_decode.nodes.csv
.venv/bin/model2hardware validate outputs/m2b/kimi3_decode.json
```

`build-kimi3` 的目标速率必填，可用 `--history-tokens` 修改默认历史长度 4096；`--sources-root` 与 `--manifest` 可指向同一固定资料的其他存放位置。它只支持已审阅的 M0 收据，不接受任意 revision 或格式覆盖。与 `scenario` 不同，它输出包含快照、IR、部分计数的 Artifact，可由 `validate` 重读。

M2 B 已展开 93 层中的 KDA、潜空间 MLA、AttnRes、LatentMoE、dense/共享 MLP、SiTU 与 Norm 的数学数据流。状态 `partial` 为预期：普通投影使用已审阅矩阵乘公式，批注意力/动态专家矩阵乘及其他算子尚未计数；根节点总量为 null，`known_subtotal` 不是全模型工作量。显式 FP32 步骤有对应证据，其余精度与全部容量继续未知。

当前仍显式保留 KDA 输出 Norm 默认 eps、物理 cache/状态寻址、cache/query 转换、路由运行时细节、专家格式及 logits 后处理的核验缺口。细化后的 `unsupported` 数量不能与 A 批整模块占位数量直接比较，更不能据此计算支持百分比。新结果放在 `outputs/m2b/`，旧的 `outputs/m2/` 产物不会自动升级或覆盖。

JSON 包含完整已生成的层级、Tensor、状态、来源与缺口；CSV 从同一对象导出节点、计数、状态和来源，不把空值写成 0。两种导出均确定性序列化，不覆盖不同内容的旧文件；多文件导出不是事务，若第二个路径冲突，第一个文件可能已生成。选择新路径保留旧结果，不手动篡改来源收据绕过校验。

数学路径展开不等于 B 全量验收；尚未实现全部工作量/容量/逻辑流量，没有可视化页面、物理 HBM 带宽或预测时延。`validate` 的 `valid` 仍只表示结构校验通过。

## 检查命令

推荐统一入口：

```bash
make check-env
make check
make preflight
```

`check-env` 检查 Python 3.12、仓库虚拟环境隔离、直接/构建依赖版本、项目安装来源、包元数据、pip 一致性和输出目录可写性，输出非敏感版本清单。高磁盘使用率只报警，不自动删除文件。`check` 再执行 pytest、ruff、mypy 及差异检查；`preflight` 额外运行 M0 全部来源摘要和 695 项静态核验，默认报告到 `outputs/preflight/m0-latest/`，不覆盖原 M0 报告。

`m0-latest` 是可重建的预检产物目录，重跑会更新其中的同名生成文件；需保留不同预检结果时指定新目录，例如 `make preflight M0_REPORT_DIR=outputs/preflight/my-run`。各命令均不联网，不执行上游模型代码。也可以直接运行：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m ruff format --check src tests scripts
.venv/bin/python -m mypy
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
git diff --check
```

pytest 同时收集 `tests/` 的产品/环境用例和 `evals/m0/` 的既有 26 个测试；测试不会联网采集或加载完整权重。ruff 覆盖 `src/`、`tests/`、`scripts/`；mypy 严格检查产品包及预检脚本。M0 工具没有被此次工程接入改写或补做类型迁移。单独运行 pytest 不等于重跑来源摘要与 695 项审计；需执行 `make preflight` 或 `evals/m0/README.md` 中的完整核验命令。

## M2 启动前检查结论

2026-11-30 本机检查：Python 3.12.14 的项目环境、依赖一致性、单元测试、ruff/mypy、离线 wheel 构建及 wheel 内 CLI 均通过；311 个来源摘要和 695 项静态审计通过，五个 M0 文件与原报告逐字节一致。未发现阻止当前 M2 静态开发的环境问题。

环境准备时曾触发磁盘高占用告警；M2 本轮复检可用约 63 GiB，未触发告警。空间动态以 `make preflight` 为准，仍不下载约 1.56 TB 的完整权重。没有清理其他项目文件，也没有改动全局 Conda/Python 或 shell 配置。未自动安装新增 IDE 扩展，IDE 既有解释器选择需按上文核对。

M0-03 的外部依赖内部算子语义、M0-04 的具体精度/布局和 M0-05 的独立公式基准，属于 M2 逐模块实现及验收前处理的技术工作，不是安装 PyTorch/FLA/Transformers 就能解决的环境问题。保留未知，相关子模块核验完成后再输出完整数值；M0-06 的 kernel/collective 条件仍在 M4 完成。M2 已启动，首批产物不关闭这些技术项。

## 分工入口与后续关口

| 位置 | 用途 |
| --- | --- |
| `src/model2hardware/contracts.py` | 版本化契约原型；修改前同步 SPEC，不当作已冻结的公共 API |
| `src/model2hardware/validation.py` | 层级和数据/控制 DAG 校验，不承担算子展开或资源计算 |
| `src/model2hardware/cli.py` | 本地校验、Schema/场景导出、部分模型构造和空目录查询 |
| `src/model2hardware/scenarios.py` | 已采纳的 KIMI 基线场景构造、固定配置摘要及长度上限读取，不是模型适配器 |
| `src/model2hardware/snapshots.py` | 固定 M0 收据及本批使用资料的哈希、路径校验，不执行上游代码 |
| `src/model2hardware/kimi3.py` | 增量 Decode 适配器；逐层结构、跨层/跨步状态和未展开区域 |
| `src/model2hardware/kimi3_ops.py` | 模块内部逻辑算子与 Tensor 展开；动态专家批次和条件化格式边界 |
| `src/model2hardware/analysis.py` | 首批矩阵乘计数及未知向上汇总，不是完整资源引擎 |
| `src/model2hardware/exports.py` | 同一 Artifact 的节点与计数 CSV 导出 |
| `src/model2hardware/devices.py` | 空目录与建议不可用状态，未实现型号匹配 |
| `tests/fixtures/` | 与真实模型分离的有效图、无效场景及测试变体 |
| `catalog/` | 器件资料规则；目前无真实产品记录 |

M1-D01～D06 已确认为执行基线，不再等待用户重新选择。数据格式继续采用草案版本协作，不擅自升为稳定 API；后续变更需同步 SPEC、版本及测试并评审。`AnalysisResult.complete_for_reported_metrics` 只表示已报告的指标都有数值，不证明全部节点或指标已覆盖，顶层语义覆盖仍为 `not_verified`。

M2 后续补齐 B 的依赖/格式证据、接入权重存储元数据并完成 C 的资源核算。M3 再提供本地 Web 与离线交互 HTML。不得为了让测试通过，将未知精度、算子、运行时行为或器件参数填成默认事实。
